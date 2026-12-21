"""A paused approval survives a restart when state is in Postgres.

Runs only when STEWARD_TEST_DATABASE_URL points at a scratch Postgres (CI starts one).
"""

import os

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from tau2.data_model.message import UserMessage

from steward.agents.langgraph_agent import LangGraphAgent, to_langchain
from steward.checkpoint import open_checkpointer
from tests.test_guarded_graph import (
    RETURN_BOTTLE,
    ScriptedHelper,
    ScriptedModel,
    authenticated_with_order,
    call,
)

DB_URL = os.getenv("STEWARD_TEST_DATABASE_URL")


def test_no_database_url_means_memory():
    with open_checkpointer("") as saver:
        assert isinstance(saver, InMemorySaver)


@pytest.mark.skipif(not DB_URL, reason="set STEWARD_TEST_DATABASE_URL to a scratch Postgres")
def test_paused_approval_resumes_after_restart():
    # Build the conversation up to the customer's "yes" in memory, then move to Postgres.
    agent, env, state, _ = authenticated_with_order([], confirmations=[True])
    history = agent.graph.get_state({"configurable": {"thread_id": state.thread_id}}).values
    config = {"configurable": {"thread_id": f"restart-{state.thread_id}"}}

    def guarded_graph(saver, replies):
        helper = ScriptedHelper(messages=iter([]), confirmations=[True])
        other = LangGraphAgent(
            tools=env.get_tools(),
            domain_policy=env.get_policy(),
            chat_model=ScriptedModel(messages=iter(replies)),
            helper_model=helper,
            guarded=True,
            approval_limit=10.0,
        )
        return other.graph.builder.compile(checkpointer=saver)

    with open_checkpointer(DB_URL) as saver:  # server 1: runs until the pause
        graph = guarded_graph(saver, [call("return_delivered_order_items", RETURN_BOTTLE, "t4")])
        graph.update_state(config, history, as_node="respond")
        yes = to_langchain(UserMessage(role="user", content="yes"))
        result = graph.invoke({"messages": yes}, config)
        assert result["__interrupt__"][0].value["refund"] == 54.04

    with open_checkpointer(DB_URL) as saver:  # server 2: fresh process, same database
        graph = guarded_graph(saver, [])
        assert graph.get_state(config).next == ("approve",)
        result = graph.invoke(Command(resume={"approved": True, "note": "ok"}), config)
        assert result["messages"][-1].tool_calls[0]["name"] == "return_delivered_order_items"


@pytest.mark.skipif(not DB_URL, reason="set STEWARD_TEST_DATABASE_URL to a scratch Postgres")
def test_operator_inbox_in_postgres():
    from steward.api.inbox import PostgresInbox

    with open_checkpointer(DB_URL) as saver:
        inbox = PostgresInbox(saver.conn)
        item = inbox.add("thread-x", "approval", {"refund": 1200.5})
        assert inbox.get(item["id"])["payload"] == {"refund": 1200.5}
        assert inbox.resolve(item["id"], "approved", "ok")["status"] == "approved"
        assert inbox.resolve(item["id"], "denied", None) is None  # decided only once
        assert inbox.recent()[0]["id"] == item["id"]
