"""Steward's guarded agent graph.

    authenticate -> classify -> plan -> guard -> confirm -> approve -> execute
                                  ^       |         |          |          |
                                  +-------+---------+----------+          v
                                  plan -> respond -> END            (next turn)

- authenticate: folds new tool results into the shop facts (who is logged in,
  which orders were looked up, refunds so far). Code only.
- classify: a small model tags what the customer is asking for.
- plan: the agent model reads the conversation and replies or proposes one tool call.
- guard: plain-code policy rules check every write (steward.guard). A blocked call
  goes back to the model as a tool error it must explain to the customer.
- confirm: a small model checks the customer said yes to this exact change.
- approve: refunds over the limit pause with interrupt() until an operator answers.
- execute: runs the tool. With no executor (τ-bench runs), the graph ends on the
  tool call and τ-bench runs it against its own database.
- respond: checks the reply states the refund total before it goes out.

Every step reports itself on the "custom" stream so the web app can draw a trace.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import asdict
from typing import Annotated, Any, Literal, TypedDict

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from pydantic import BaseModel, Field, create_model

from steward.clients import Client, load_client
from steward.guard import Context
from steward.settings import Money

STEWARD_NOTE = """

# Steward checks
Every change passes a policy guard and a confirmation check before it runs.
If a tool result starts with "Blocked", "Not confirmed" or "Denied", nothing was changed:
follow the instruction in it and explain the outcome to the user in plain words.

# Choosing what to change
Before you propose a change, check the exact item, option, address or reason against
everything the user has said in this conversation:
- List every condition the user stated (options, budget, "the same as in my other
  order", "the cheapest one in this order") and check your choice against each one.
- If the user refers to another order or item, look it up before choosing.
- If more than one item meets every condition equally, list them and let the user choose;
  do not pick or recommend one yourself.
- If the user's choice contradicts something they said earlier or something you looked
  up, point it out once and ask which they want before you continue."""

CLASSIFY_PROMPT = """You tag customer messages sent to {business}'s support agent.
Return every intent the customer's latest message expresses, from this list:
{intents}
The message may be in any language."""


def classify_prompt(client: Client) -> str:
    lines = "\n".join(f"- {name}: {meaning}" for name, meaning in client.intents.items())
    return CLASSIFY_PROMPT.format(business=client.business, intents=lines)


CONFIRM_PROMPT = """You check one rule of customer service: before any change, the agent must
list the action details and the customer must explicitly confirm (yes).
Given the agent's last message to the customer, the customer's reply, and the change the
agent is about to make, answer confirmed=true only if the agent's message described this
change and the customer clearly agreed to it. Any language."""

REFUND_PROMPT = """[Steward check, not from the customer] Your reply must state the total
refunded to the customer in this conversation so far: {total}{breakdown}. Rewrite
your reply so it includes that amount, in the customer's language. Reply to the customer
only; do not mention this check."""


class Intents(BaseModel):
    """What the classifier returns; each client narrows it to its own intents."""

    intents: list[str] = Field(description="Every intent in the latest message")


def intents_model(client: Client) -> type[Intents]:
    names = tuple(client.intents)
    return create_model(
        "Intents",
        __base__=Intents,
        intents=(list[Literal[names]], Field(description="Every intent in the latest message")),
    )


class Confirmation(BaseModel):
    confirmed: bool
    reason: str = Field(description="One short sentence")


class StewardState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    facts: dict  # the client guard's facts, read from tool results
    intents: list[str]
    warned_orders: list[str]  # orders or reservations given a one-time warning
    verdict: dict | None  # the guard's verdict on the pending write
    shop_writes: list[dict]  # writes the executor ran, to rebuild this visitor's shop
    cost_usd: float  # model spend so far in this conversation


# A tool runner gets (tool, args, earlier successful writes) and returns
# (result text, is_error). None means "hand the call back" (τ-bench runs it).
Executor = Callable[[str, dict, list[dict]], tuple[str, bool]]
Pricer = Callable[[AIMessage], float]


def _emit(event: dict) -> None:
    get_stream_writer()(event)


def _text(message: AIMessage) -> str:
    if isinstance(message.content, str):
        return message.content
    return "".join(
        b.get("text", "")
        for b in message.content
        if isinstance(b, dict) and b.get("type") == "text"
    )


def _numbers(text: str) -> list[float]:
    values = []
    for raw in re.findall(r"\d[\d,]*(?:\.\d+)?", text):
        try:
            values.append(float(raw.replace(",", "")))
        except ValueError:
            continue
    return values


def states_amount(text: str, amount: float) -> bool:
    return any(abs(v - amount) < 0.006 for v in _numbers(text))


def last_exchange(messages: list[AnyMessage]) -> tuple[str, str] | None:
    """The agent's last message to the customer and what the customer said after it."""
    replies: list[str] = []
    for message in reversed(messages[:-1]):  # skip the tool-call message itself
        if isinstance(message, HumanMessage):
            replies.append(str(message.content))
        elif isinstance(message, AIMessage) and not message.tool_calls and _text(message):
            return (_text(message), "\n".join(reversed(replies))) if replies else None
    return None


def build_guarded_graph(
    *,
    agent_model: BaseChatModel,
    helper_model: BaseChatModel,
    tool_schemas: list[dict],
    system_prompt: str,
    price: Pricer,
    executor: Executor | None = None,
    money: Money | None = None,
    approval_limit: float | None = None,
    checkpointer: Any = None,
    client: Client | None = None,
):
    """approval_limit is in the shop's currency; by default the client's dollar limit
    converted. client picks the guard, intents and checks (default: the online shop)."""
    client = client or load_client("retail")
    guard_module = client.guard
    empty_facts, update_facts = guard_module.empty_facts, guard_module.update_facts
    money = money or Money()
    if approval_limit is None:
        approval_limit = money.approval_limit(client.approval_limit_usd)
    agent = agent_model.bind_tools(tool_schemas, parallel_tool_calls=False)
    if isinstance(agent_model, ChatAnthropic):
        # Two cache breakpoints: the system block caches tools + policy across
        # conversations; the top-level one follows the end of this conversation.
        agent = agent.bind(cache_control={"type": "ephemeral"})
    system = SystemMessage(
        content=[
            {
                "type": "text",
                "text": system_prompt + STEWARD_NOTE,
                "cache_control": {"type": "ephemeral"},
            }
        ]
    )
    classifier = helper_model.with_structured_output(intents_model(client), include_raw=True)
    classify_system = classify_prompt(client)
    confirmer = helper_model.with_structured_output(Confirmation, include_raw=True)

    def cost(state: StewardState, *messages: AIMessage | None) -> float:
        return state.get("cost_usd", 0.0) + sum(price(m) for m in messages if m is not None)

    # --- nodes ------------------------------------------------------------------

    def authenticate(state: StewardState) -> dict:
        messages = state["messages"]
        facts = state.get("facts") or empty_facts()
        results: list[ToolMessage] = []
        for message in reversed(messages):
            if not isinstance(message, ToolMessage):
                break
            results.append(message)
        if not results:
            return {"facts": facts}
        calls = {}
        for message in reversed(messages):
            if isinstance(message, AIMessage):
                calls = {c["id"]: c for c in message.tool_calls}
                break
        was = facts.get("user_id")
        for result in reversed(results):
            call = calls.get(result.tool_call_id)
            if call is None:
                continue
            facts = update_facts(
                facts, call["name"], call["args"], result.content, result.status == "error"
            )
        if facts.get("user_id") and facts.get("user_id") != was:
            _emit({"step": "authenticate", "user_id": facts["user_id"]})
        return {"facts": facts}

    def classify(state: StewardState) -> dict:
        last = state["messages"][-1]
        if not isinstance(last, HumanMessage):
            return {}
        out = classifier.invoke(
            [SystemMessage(content=classify_system), HumanMessage(content=str(last.content))],
            config={"run_name": "classify-intent"},
        )
        found = list(out["parsed"].intents) if out.get("parsed") else []
        _emit({"step": "classify", "intents": found})
        merged = sorted(set(state.get("intents", [])) | set(found))
        return {"intents": merged, "cost_usd": cost(state, out.get("raw"))}

    def plan(state: StewardState) -> dict:
        reply = agent.invoke(
            [system, *state["messages"]], config={"run_name": "generate-agent-reply"}
        )
        calls = [{"tool": c["name"], "args": c["args"]} for c in reply.tool_calls]
        _emit({"step": "plan", "tool_calls": calls} if calls else {"step": "plan", "reply": True})
        return {"messages": [reply], "verdict": None, "cost_usd": cost(state, reply)}

    def guard(state: StewardState) -> dict:
        call = state["messages"][-1].tool_calls[0]
        ctx = Context(
            intents=frozenset(state.get("intents", [])),
            warned_orders=frozenset(state.get("warned_orders", [])),
            approval_limit=approval_limit,
            money=money,
        )
        verdict = guard_module.check(
            call["name"], call["args"], state.get("facts") or empty_facts(), ctx
        )
        _emit({"step": "guard", "tool": call["name"], **asdict(verdict)})
        if verdict.kind != "block":
            return {"verdict": asdict(verdict)}
        update: dict = {
            "verdict": asdict(verdict),
            "messages": [
                ToolMessage(
                    content=f"Blocked by policy guard ({verdict.rule}): {verdict.reason}",
                    tool_call_id=call["id"],
                    status="error",
                )
            ],
        }
        if verdict.rule in getattr(guard_module, "WARN_ONCE", ()):
            key = call["args"].get("order_id") or call["args"].get("reservation_id")
            update["warned_orders"] = [*state.get("warned_orders", []), key]
        return update

    def confirm(state: StewardState) -> dict:
        call = state["messages"][-1].tool_calls[0]
        exchange = last_exchange(state["messages"])
        confirmed, raw, why = False, None, "The customer has not replied to a summary yet."
        if exchange is not None:
            agent_text, customer_text = exchange
            out = confirmer.invoke(
                [
                    SystemMessage(content=CONFIRM_PROMPT),
                    HumanMessage(
                        content=(
                            f"Agent's last message:\n{agent_text}\n\n"
                            f"Customer's reply:\n{customer_text}\n\n"
                            f"Change about to be made:\n{call['name']}"
                            f"({json.dumps(call['args'], ensure_ascii=False)})"
                        )
                    ),
                ],
                config={"run_name": "check-confirmation"},
            )
            raw = out.get("raw")
            if out.get("parsed"):
                confirmed, why = out["parsed"].confirmed, out["parsed"].reason
        _emit({"step": "confirm", "tool": call["name"], "confirmed": confirmed, "reason": why})
        update: dict = {"cost_usd": cost(state, raw)}
        if not confirmed:
            update["messages"] = [
                ToolMessage(
                    content=(
                        "Not confirmed by the customer: before this change, list the action "
                        "details to the customer and get an explicit yes. Nothing was changed."
                    ),
                    tool_call_id=call["id"],
                    status="error",
                )
            ]
        return update

    def approve(state: StewardState) -> dict:
        call = state["messages"][-1].tool_calls[0]
        verdict = state["verdict"] or {}
        decision = interrupt(
            {
                "tool": call["name"],
                "args": call["args"],
                "refund": verdict.get("refund"),
                "reason": verdict.get("reason"),
                "user_id": (state.get("facts") or {}).get("user_id"),
            }
        )
        approved = bool(decision.get("approved"))
        _emit({"step": "approve", "approved": approved, "note": decision.get("note")})
        if approved:
            return {}
        note = decision.get("note") or "no reason given"
        return {
            "messages": [
                ToolMessage(
                    content=(
                        f"Denied by an operator ({note}). Nothing was changed. Tell the customer "
                        "the request was reviewed and could not be approved."
                    ),
                    tool_call_id=call["id"],
                    status="error",
                )
            ]
        }

    def execute(state: StewardState) -> dict:
        if executor is None:
            return {}
        message = state["messages"][-1]
        writes = list(state.get("shop_writes", []))
        results = []
        for call in message.tool_calls:
            content, error = executor(call["name"], call["args"], writes)
            _emit({"step": "execute", "tool": call["name"], "error": error})
            if call["name"] in client.write_tools and not error:
                writes.append({"tool": call["name"], "args": call["args"]})
            results.append(
                ToolMessage(
                    content=content, tool_call_id=call["id"], status="error" if error else "success"
                )
            )
        return {"messages": results, "shop_writes": writes}

    def respond(state: StewardState) -> dict:
        facts = state.get("facts") or empty_facts()
        draft = state["messages"][-1]
        total = guard_module.refund_total(facts) if client.state_refund_total else 0.0
        if total <= facts.get("reported_refund_total", 0.0) + 0.005:
            _emit({"step": "respond"})
            return {}
        if states_amount(_text(draft), total):
            _emit({"step": "respond", "refund_total": total})
            return {"facts": {**facts, "reported_refund_total": total}}
        refunds = facts.get("refunds", [])
        breakdown = (
            " (" + ", ".join(f"{r['order_id']}: {money.format(r['amount'])}" for r in refunds) + ")"
            if len(refunds) > 1
            else ""
        )
        note = HumanMessage(
            content=REFUND_PROMPT.format(total=money.format(total), breakdown=breakdown)
        )
        rewrite = agent_model.invoke(
            [system, *state["messages"][:-1], note], config={"run_name": "add-refund-total"}
        )
        _emit({"step": "respond", "refund_total": total, "rewritten": True})
        return {
            "messages": [RemoveMessage(id=draft.id), AIMessage(content=_text(rewrite))],
            "facts": {**facts, "reported_refund_total": total},
            "cost_usd": cost(state, rewrite),
        }

    # --- routing ----------------------------------------------------------------

    def after_plan(state: StewardState) -> str:
        message = state["messages"][-1]
        if not message.tool_calls:
            return "respond"
        return "guard" if message.tool_calls[0]["name"] in client.write_tools else "execute"

    def after_guard(state: StewardState) -> str:
        return "plan" if state["verdict"]["kind"] == "block" else "confirm"

    def after_confirm(state: StewardState) -> str:
        if isinstance(state["messages"][-1], ToolMessage):
            return "plan"
        return "approve" if state["verdict"]["kind"] == "needs_approval" else "execute"

    def after_approve(state: StewardState) -> str:
        return "plan" if isinstance(state["messages"][-1], ToolMessage) else "execute"

    def after_execute(state: StewardState) -> str:
        return END if executor is None else "authenticate"

    graph = StateGraph(StewardState)
    for name, node in [
        ("authenticate", authenticate),
        ("classify", classify),
        ("plan", plan),
        ("guard", guard),
        ("confirm", confirm),
        ("approve", approve),
        ("execute", execute),
        ("respond", respond),
    ]:
        graph.add_node(name, node)
    graph.add_edge(START, "authenticate")
    graph.add_edge("authenticate", "classify")
    graph.add_edge("classify", "plan")
    graph.add_conditional_edges("plan", after_plan, ["respond", "guard", "execute"])
    graph.add_conditional_edges("guard", after_guard, ["plan", "confirm"])
    graph.add_conditional_edges("confirm", after_confirm, ["plan", "approve", "execute"])
    graph.add_conditional_edges("approve", after_approve, ["plan", "execute"])
    graph.add_conditional_edges("execute", after_execute, ["authenticate", END])
    graph.add_edge("respond", END)
    return graph.compile(checkpointer=checkpointer)
