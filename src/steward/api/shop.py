"""Each visitor's private copy of a client's τ-bench database (shop or airline).

The web API runs on serverless functions, so a conversation's next message may
land on another instance. Instead of keeping a database copy in memory, the graph
state records every successful write, and each tool call rebuilds the visitor's
copy from the pinned database plus those writes. Writes are deterministic, so the
replay gives the same database every time, and the shared data never changes.
"""

from __future__ import annotations

from functools import cache

from tau2.data_model.message import ToolCall
from tau2.environment.environment import Environment

from steward.clients import Client, load_client


def shop_for(writes: list[dict], client: Client | None = None) -> Environment:
    env = (client or load_client("retail")).environment()  # fresh copy of the database
    for i, write in enumerate(writes):
        env.get_response(ToolCall(id=f"replay-{i}", name=write["tool"], arguments=write["args"]))
    return env


def tool_runner(client: Client):
    """Executor for the guarded graph: run one tool on this visitor's copy."""

    def run_tool(name: str, args: dict, writes: list[dict]) -> tuple[str, bool]:
        result = shop_for(writes, client).get_response(
            ToolCall(id="call", name=name, arguments=args)
        )
        return result.content or "", bool(result.error)

    return run_tool


run_tool = tool_runner(load_client("retail"))  # the online shop, as before


@cache
def shop_basics(name: str = "retail") -> tuple[list, str]:
    env = load_client(name).environment()
    return env.get_tools(), env.get_policy()


@cache
def demo_customers(name: str = "retail", limit: int = 8) -> list[dict]:
    client = load_client(name)
    return client.accounts.demo_accounts(client.environment(), client.demo_customers, limit)
