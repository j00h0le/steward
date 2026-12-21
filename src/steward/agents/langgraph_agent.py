"""LangGraph graphs wrapped as τ-bench half-duplex agents.

Two agents share this wrapper:
- "langgraph": one node that calls the model with the domain tools bound (week 1).
- "steward": the guarded graph (steward.agents.graph): authenticate, classify, plan,
  guard, confirm, approve, respond.

τ-bench's orchestrator executes the tool calls against its own database either way,
so scores come from the official scorer. In benchmark runs the operator is a rule:
a refund the guard sent for approval has already passed every policy rule, so the
stand-in operator approves it and the run never waits for a person.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from typing import Annotated, Any, TypedDict

import litellm
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict
from tau2.agent.base_agent import HalfDuplexAgent, ValidAgentInputMessage
from tau2.agent.llm_agent import AGENT_INSTRUCTION, SYSTEM_PROMPT
from tau2.data_model.message import (
    AssistantMessage,
    Message,
    MultiToolMessage,
    UserMessage,
)
from tau2.data_model.message import ToolCall as Tau2ToolCall
from tau2.data_model.message import ToolMessage as Tau2ToolMessage
from tau2.environment.tool import Tool

from steward import tracing
from steward.agents.graph import build_guarded_graph
from steward.clients import Client
from steward.settings import (
    AGENT_LLM_ARGS,
    AGENT_MODEL,
    HELPER_LLM_ARGS,
    HELPER_MODEL,
    Money,
    bare_model_id,
)


class GraphState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


class LangGraphAgentState(BaseModel):
    """Conversation kept as LangChain messages so model content blocks survive replay."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    messages: list[Any]
    thread_id: str = ""  # checkpointer thread (guarded graph only)
    cost_usd: float = 0.0  # model spend reported to τ-bench so far


# --- message conversion -----------------------------------------------------------


def to_langchain(message: Message) -> list[AnyMessage]:
    """Convert one τ-bench message into LangChain messages."""
    if isinstance(message, UserMessage):
        return [HumanMessage(content=message.content or "")]
    if isinstance(message, MultiToolMessage):
        return [m for tm in message.tool_messages for m in to_langchain(tm)]
    if isinstance(message, Tau2ToolMessage):
        return [
            ToolMessage(
                content=message.content or "",
                tool_call_id=message.id,
                status="error" if message.error else "success",
            )
        ]
    if isinstance(message, AssistantMessage):
        tool_calls = [
            {"id": tc.id, "name": tc.name, "args": tc.arguments, "type": "tool_call"}
            for tc in message.tool_calls or []
        ]
        return [AIMessage(content=message.content or "", tool_calls=tool_calls)]
    raise TypeError(f"Unsupported message type: {type(message).__name__}")


def _text_of(message: AIMessage) -> str | None:
    if isinstance(message.content, str):
        return message.content or None
    parts = [
        block.get("text", "")
        for block in message.content
        if isinstance(block, dict) and block.get("type") == "text"
    ]
    text = "".join(parts).strip()
    return text or None


def _cost_of(model: str, usage: dict | None) -> float:
    if not usage:
        return 0.0
    details = usage.get("input_token_details") or {}
    # LangChain reports cache writes per lifetime (5m, 1h) and then sets cache_creation to 0.
    cache_writes = sum(
        details.get(k) or 0
        for k in ("cache_creation", "ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens")
    )
    try:
        prompt_cost, completion_cost = litellm.cost_per_token(
            model=model,
            prompt_tokens=usage.get("input_tokens", 0),
            completion_tokens=usage.get("output_tokens", 0),
            cache_read_input_tokens=details.get("cache_read", 0) or 0,
            cache_creation_input_tokens=cache_writes,
        )
    except Exception:  # unknown model in the price map: report 0, never crash a run
        return 0.0
    return prompt_cost + completion_cost


def to_tau2(message: AIMessage, model: str, cost: float | None = None) -> AssistantMessage:
    """Convert the model's reply into a τ-bench assistant message.

    cost overrides the reply's own price, for graphs that made several model calls.
    """
    tool_calls = [
        Tau2ToolCall(id=tc["id"], name=tc["name"], arguments=tc["args"])
        for tc in message.tool_calls
    ] or None
    usage = dict(message.usage_metadata) if message.usage_metadata else None
    return AssistantMessage(
        role="assistant",
        # τ-bench treats a message as text XOR tool calls; tool calls win.
        content=None if tool_calls else (_text_of(message) or ""),
        tool_calls=tool_calls,
        cost=_cost_of(model, usage) if cost is None else cost,
        usage={
            "prompt_tokens": usage.get("input_tokens", 0),
            "completion_tokens": usage.get("output_tokens", 0),
        }
        if usage
        else None,
    )


# --- graph ------------------------------------------------------------------------


def bind_model(llm: BaseChatModel, tools: list[Tool]):
    """Bind the domain tools, plus prompt caching when talking to Claude directly."""
    bound = llm.bind_tools([t.openai_schema for t in tools])
    if isinstance(llm, ChatAnthropic):
        # Top-level auto-caching: a breakpoint that follows the end of the conversation.
        bound = bound.bind(cache_control={"type": "ephemeral"})
    return bound


def cached_system(system_prompt: str) -> SystemMessage:
    """System prompt with its own cache breakpoint.

    Tools and the ~7k-token policy are identical in every conversation. Without a
    breakpoint here, each conversation wrote them to the cache again (cache writes
    cost 1.25x input); with it, later conversations read them at 0.1x. Same two
    breakpoints as the baseline's litellm injection points.
    """
    return SystemMessage(
        content=[{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}]
    )


def build_graph(llm: BaseChatModel, tools: list[Tool], system_prompt: str):
    """One-node graph: the model reads the conversation and replies or calls a tool."""
    bound = bind_model(llm, tools)
    system = cached_system(system_prompt)

    def call_model(state: GraphState) -> dict:
        reply = bound.invoke(
            [system, *state["messages"]],
            config={"run_name": "generate-agent-reply"},
        )
        return {"messages": [reply]}

    graph = StateGraph(GraphState)
    graph.add_node("call_model", call_model)
    graph.add_edge(START, "call_model")
    graph.add_edge("call_model", END)
    return graph.compile()


def make_chat_model(model: str, llm_args: dict | None = None) -> ChatAnthropic:
    args = dict(AGENT_LLM_ARGS if llm_args is None else llm_args)
    args.pop("cache_control_injection_points", None)  # litellm-only; see build_graph
    return ChatAnthropic(model=bare_model_id(model), max_retries=3, **args)


Operator = Callable[[dict], dict]


def rule_operator(request: dict) -> dict:
    """Benchmark stand-in for a person: the guard already passed every policy rule."""
    return {"approved": True, "note": "auto-approved in benchmark mode (within policy)"}


class LangGraphAgent(HalfDuplexAgent[LangGraphAgentState]):
    def __init__(
        self,
        tools: list[Tool],
        domain_policy: str,
        llm: str = AGENT_MODEL,
        llm_args: dict | None = None,
        chat_model: BaseChatModel | None = None,
        *,
        guarded: bool = False,
        helper_model: BaseChatModel | None = None,
        operator: Operator = rule_operator,
        money: Money | None = None,
        approval_limit: float | None = None,
        client: Client | None = None,
    ):
        super().__init__(tools=tools, domain_policy=domain_policy)
        self.llm = llm
        self.guarded = guarded
        self.operator = operator
        self.system_prompt = SYSTEM_PROMPT.format(
            domain_policy=domain_policy, agent_instruction=AGENT_INSTRUCTION
        )
        model = chat_model or make_chat_model(llm, llm_args)
        if guarded:
            helper = helper_model or ChatAnthropic(
                model=bare_model_id(HELPER_MODEL), max_retries=3, **HELPER_LLM_ARGS
            )
            self.graph = build_guarded_graph(
                agent_model=model,
                helper_model=helper,
                tool_schemas=[t.openai_schema for t in tools],
                system_prompt=self.system_prompt,
                price=self._price,
                money=money,
                approval_limit=approval_limit,
                checkpointer=InMemorySaver(),
                client=client,
            )
        else:
            self.graph = build_graph(model, tools, self.system_prompt)

    @staticmethod
    def _price(message: AIMessage) -> float:
        model = (message.response_metadata or {}).get("model_name") or AGENT_MODEL
        usage = dict(message.usage_metadata) if message.usage_metadata else None
        return _cost_of(model if "/" in model else f"anthropic/{model}", usage)

    def get_init_state(self, message_history: list[Message] | None = None) -> LangGraphAgentState:
        history = [m for msg in message_history or [] for m in to_langchain(msg)]
        return LangGraphAgentState(messages=history, thread_id=uuid.uuid4().hex)

    def generate_next_message(
        self, message: ValidAgentInputMessage, state: LangGraphAgentState
    ) -> tuple[AssistantMessage, LangGraphAgentState]:
        if self.guarded:
            return self._generate_guarded(message, state)
        result = self.graph.invoke(
            {"messages": [*state.messages, *to_langchain(message)]},
            config={"callbacks": tracing.langchain_callbacks(), "run_name": "respond-to-customer"},
        )
        state.messages = result["messages"]
        reply = state.messages[-1]
        assert isinstance(reply, AIMessage), "graph must end on a model reply"
        return to_tau2(reply, self.llm), state

    def _generate_guarded(
        self, message: ValidAgentInputMessage, state: LangGraphAgentState
    ) -> tuple[AssistantMessage, LangGraphAgentState]:
        config = {
            "configurable": {"thread_id": state.thread_id},
            "callbacks": tracing.langchain_callbacks(),
            "run_name": "respond-to-customer",
        }
        new = to_langchain(message)
        if not self.graph.get_state(config).values:  # first turn: seed any prior history
            new = [*state.messages, *new]
        payload: Any = {"messages": new}
        while True:
            result = self.graph.invoke(payload, config=config)
            interrupts = result.get("__interrupt__") or []
            if not interrupts:
                break
            payload = Command(resume=self.operator(interrupts[0].value))
        values = self.graph.get_state(config).values
        state.messages = values["messages"]
        total = values.get("cost_usd", 0.0)
        turn_cost, state.cost_usd = total - state.cost_usd, total
        reply = state.messages[-1]
        assert isinstance(reply, AIMessage), "graph must end on a model reply"
        return to_tau2(reply, self.llm, cost=turn_cost), state


def create_langgraph_agent(tools, domain_policy, **kwargs) -> LangGraphAgent:
    """τ-bench agent factory (registered as 'langgraph_agent')."""
    return LangGraphAgent(
        tools=tools,
        domain_policy=domain_policy,
        llm=kwargs.get("llm") or AGENT_MODEL,
        llm_args=kwargs.get("llm_args"),
    )


def create_steward_agent(
    tools, domain_policy, money: Money | None = None, client: Client | None = None, **kwargs
):
    """τ-bench agent factory for the guarded graph (registered per client and language,
    since the Korean packs price in won)."""
    return LangGraphAgent(
        tools=tools,
        domain_policy=domain_policy,
        llm=kwargs.get("llm") or AGENT_MODEL,
        llm_args=kwargs.get("llm_args"),
        guarded=True,
        money=money,
        client=client,
    )
