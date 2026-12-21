"""FastAPI app for the Steward demo: customer chat, step trace and operator console.

Routes live under /svc/api so Vercel Services can send them to this app while the
Next.js frontend (web/) serves every other path.

    GET  /svc/api/customers?client=     test accounts a visitor can play
    POST /svc/api/chat                  send a message (to the retail or airline
                                        client); server-sent events stream each
                                        graph step, then the reply or a pause
    GET  /svc/api/chat/{thread_id}      the conversation so far, and whether it waits
    GET  /svc/api/inbox                 operator inbox: approvals and handoffs
    POST /svc/api/inbox/{id}/decide     approve or deny; the paused run resumes

Set DEMO_PASSWORD to require HTTP basic auth (any user name) on every route.
Each visitor is rate limited and the whole demo has a daily model budget
(steward.api.limits). A conversation's id starts with its client's name.
"""

from __future__ import annotations

import base64
import json
import os
import secrets
import uuid
from collections.abc import Iterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command
from pydantic import BaseModel, Field

from steward import tracing
from steward.agents.graph import build_guarded_graph
from steward.agents.langgraph_agent import LangGraphAgent, make_chat_model
from steward.api.inbox import Inbox, MemoryInbox, PostgresInbox
from steward.api.limits import Limits, MemoryUsage, PostgresUsage, Usage, refusal, visitor_id
from steward.api.shop import demo_customers, shop_basics, tool_runner
from steward.checkpoint import open_checkpointer
from steward.clients import client_names, load_client
from steward.settings import AGENT_MODEL, HELPER_LLM_ARGS, HELPER_MODEL

PREFIX = "/svc/api"
MAX_CUSTOMER_MESSAGES = int(os.getenv("STEWARD_MAX_MESSAGES_PER_CHAT", "30"))


def require_password(request: Request) -> None:
    password = os.getenv("DEMO_PASSWORD")
    if not password:
        return
    header = request.headers.get("authorization", "")
    if header.lower().startswith("basic "):
        try:
            _, _, given = base64.b64decode(header[6:]).decode().partition(":")
        except ValueError:
            given = ""
        if secrets.compare_digest(given, password):
            return
    raise HTTPException(401, "Password required", headers={"WWW-Authenticate": "Basic"})


class ChatIn(BaseModel):
    thread_id: str | None = None
    client: str = Field(default="retail", pattern=r"^[a-z]+$")
    message: str = Field(min_length=1, max_length=2000)


class DecisionIn(BaseModel):
    approved: bool
    note: str | None = Field(default=None, max_length=500)


def default_models():
    from langchain_anthropic import ChatAnthropic

    from steward.settings import bare_model_id

    agent = make_chat_model(AGENT_MODEL)
    helper = ChatAnthropic(model=bare_model_id(HELPER_MODEL), max_retries=3, **HELPER_LLM_ARGS)
    return agent, helper


def build_graph(
    checkpointer,
    agent_model=None,
    helper_model=None,
    client: str = "retail",
    approval_limit: float | None = None,
):
    tools, policy = shop_basics(client)
    if agent_model is None or helper_model is None:
        agent_model, helper_model = default_models()
    from tau2.agent.llm_agent import AGENT_INSTRUCTION, SYSTEM_PROMPT

    spec = load_client(client)
    return build_guarded_graph(
        agent_model=agent_model,
        helper_model=helper_model,
        tool_schemas=[t.openai_schema for t in tools],
        system_prompt=SYSTEM_PROMPT.format(
            domain_policy=policy, agent_instruction=AGENT_INSTRUCTION
        ),
        price=LangGraphAgent._price,
        executor=tool_runner(spec),
        # The demo runs in English, so the limit is in dollars.
        approval_limit=spec.approval_limit_usd if approval_limit is None else approval_limit,
        checkpointer=checkpointer,
        client=spec,
    )


def build_graphs(checkpointer) -> dict:
    """One compiled graph per client, sharing the checkpointer."""
    agent_model, helper_model = default_models()
    return {
        name: build_graph(checkpointer, agent_model, helper_model, name) for name in client_names()
    }


def client_of(thread_id: str) -> str:
    """'airline-3f9c...' -> 'airline'; ids from before clients existed are retail."""
    prefix = thread_id.split("-", 1)[0]
    return prefix if "-" in thread_id and prefix in client_names() else "retail"


def visitor_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


# --- conversation views -------------------------------------------------------------


def _text(message: AIMessage) -> str:
    if isinstance(message.content, str):
        return message.content
    return "".join(
        b.get("text", "")
        for b in message.content
        if isinstance(b, dict) and b.get("type") == "text"
    )


def transcript(values: dict) -> list[dict]:
    """What the customer sees: their messages and the agent's replies."""
    out = []
    for message in values.get("messages", []):
        if isinstance(message, HumanMessage):
            out.append({"role": "customer", "text": str(message.content)})
        elif isinstance(message, AIMessage) and not message.tool_calls and _text(message):
            out.append({"role": "agent", "text": _text(message)})
    return out


def pending_interrupt(snapshot) -> dict | None:
    for task in snapshot.tasks:
        if task.interrupts:
            return task.interrupts[0].value
    return None


def new_handoffs(before: list, after: list) -> list[dict]:
    """transfer_to_human_agents calls that ran during this turn."""
    seen = {m.id for m in before}
    calls = {}
    for message in after:
        if isinstance(message, AIMessage):
            calls.update({c["id"]: c for c in message.tool_calls})
    out = []
    for message in after:
        if isinstance(message, ToolMessage) and message.id not in seen:
            call = calls.get(message.tool_call_id)
            if call and call["name"] == "transfer_to_human_agents":
                out.append({"summary": call["args"].get("summary", "")})
    return out


def sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"


# --- app ----------------------------------------------------------------------------


def create_app(
    graph_factory=build_graphs,
    inbox: Inbox | None = None,
    usage: Usage | None = None,
    limits: Limits | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        with open_checkpointer() as saver:
            graphs = graph_factory(saver)
            app.state.graphs = graphs if isinstance(graphs, dict) else {"retail": graphs}
            pool = getattr(saver, "conn", None)
            app.state.inbox = inbox or (PostgresInbox(pool) if pool is not None else MemoryInbox())
            app.state.usage = usage or (PostgresUsage(pool) if pool is not None else MemoryUsage())
            app.state.limits = limits or Limits()
            yield

    app = FastAPI(title="Steward", lifespan=lifespan, dependencies=[Depends(require_password)])

    def config(thread_id: str) -> dict:
        return {
            "configurable": {"thread_id": thread_id},
            "callbacks": tracing.langchain_callbacks(),
            "run_name": "respond-to-customer",
            "metadata": {"langfuse_session_id": thread_id, "langfuse_tags": ["demo"]},
        }

    def graph_for(request: Request, thread_id: str):
        graphs = request.app.state.graphs
        graph = graphs.get(client_of(thread_id))
        if graph is None:
            raise HTTPException(404, "No such conversation")
        return graph

    def check_budget(request: Request) -> str:
        visitor = visitor_id(visitor_ip(request))
        refused = refusal(request.app.state.usage, visitor, request.app.state.limits)
        if refused is not None:
            raise HTTPException(*refused)
        return visitor

    def finish_turn(request: Request, thread_id: str, before: list) -> dict:
        graph, inbox = graph_for(request, thread_id), request.app.state.inbox
        snapshot = graph.get_state(config(thread_id))
        after = snapshot.values.get("messages", [])
        for handoff in new_handoffs(before, after):
            inbox.add(thread_id, "handoff", handoff)
        waiting = pending_interrupt(snapshot)
        if waiting is not None:
            item = inbox.add(thread_id, "approval", {**waiting, "client": client_of(thread_id)})
            return {"type": "waiting", "inbox_id": item["id"], "request": waiting}
        last = after[-1] if after else None
        text = _text(last) if isinstance(last, AIMessage) else ""
        return {"type": "reply", "text": text}

    @app.get(f"{PREFIX}/health")
    def health() -> dict:
        return {"ok": True}

    @app.get(f"{PREFIX}/customers")
    def customers(client: str = "retail") -> list[dict]:
        if client not in client_names():
            raise HTTPException(404, "No such client")
        return demo_customers(client)

    @app.post(f"{PREFIX}/chat")
    def chat(body: ChatIn, request: Request) -> StreamingResponse:
        if body.client not in request.app.state.graphs:
            raise HTTPException(404, "No such client")
        thread_id = body.thread_id or f"{body.client}-{uuid.uuid4().hex}"
        graph = graph_for(request, thread_id)
        snapshot = graph.get_state(config(thread_id))
        if pending_interrupt(snapshot) is not None:
            raise HTTPException(409, "This conversation is waiting for an operator.")
        before = snapshot.values.get("messages", [])
        if sum(isinstance(m, HumanMessage) for m in before) >= MAX_CUSTOMER_MESSAGES:
            raise HTTPException(429, "This demo conversation is at its message limit.")
        visitor = check_budget(request)
        cost_before = snapshot.values.get("cost_usd", 0.0)

        def events() -> Iterator[str]:
            yield sse({"type": "start", "thread_id": thread_id})
            try:
                for chunk in graph.stream(
                    {"messages": [HumanMessage(content=body.message)]},
                    config(thread_id),
                    stream_mode="custom",
                ):
                    yield sse({"type": "step", **chunk})
                yield sse(finish_turn(request, thread_id, before))
            except Exception as exc:  # show the visitor something instead of a hung stream
                yield sse({"type": "error", "message": type(exc).__name__})
                raise
            finally:
                spent = graph.get_state(config(thread_id)).values.get("cost_usd", 0.0)
                request.app.state.usage.record(visitor, max(0.0, spent - cost_before))

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.get(f"{PREFIX}/chat/{{thread_id}}")
    def conversation(thread_id: str, request: Request) -> dict:
        snapshot = graph_for(request, thread_id).get_state(config(thread_id))
        return {
            "thread_id": thread_id,
            "client": client_of(thread_id),
            "messages": transcript(snapshot.values),
            "waiting": pending_interrupt(snapshot),
        }

    @app.get(f"{PREFIX}/inbox")
    def inbox_items(request: Request) -> list[dict]:
        return request.app.state.inbox.recent()

    @app.post(f"{PREFIX}/inbox/{{item_id}}/decide")
    def decide(item_id: int, body: DecisionIn, request: Request) -> dict[str, Any]:
        inbox = request.app.state.inbox
        item = inbox.get(item_id)
        if item is None or item["kind"] != "approval":
            raise HTTPException(404, "No such approval")
        graph = graph_for(request, item["thread_id"])
        visitor = check_budget(request)
        status = "approved" if body.approved else "denied"
        if inbox.resolve(item_id, status, body.note) is None:
            raise HTTPException(409, "Already decided")
        thread_id = item["thread_id"]
        values = graph.get_state(config(thread_id)).values
        before, cost_before = values.get("messages", []), values.get("cost_usd", 0.0)
        steps = []
        for chunk in graph.stream(
            Command(resume={"approved": body.approved, "note": body.note}),
            config(thread_id),
            stream_mode="custom",
        ):
            steps.append(chunk)
        spent = graph.get_state(config(thread_id)).values.get("cost_usd", 0.0)
        request.app.state.usage.record(visitor, max(0.0, spent - cost_before))
        return {"steps": steps, **finish_turn(request, thread_id, before)}

    return app


app = create_app()  # Vercel and uvicorn look for `app`; nothing connects until startup
