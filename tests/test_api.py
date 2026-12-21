"""The web API end to end with scripted models: chat, pause, operator decision."""

import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from steward.api.app import build_graph, create_app
from steward.api.inbox import MemoryInbox
from tests.test_guarded_graph import MEI_EMAIL, RETURN_BOTTLE, ScriptedHelper, ScriptedModel, call


def events(response) -> list[dict]:
    return [
        json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")
    ]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    replies = [
        # turn 1: authenticate and look up the order, then summarize
        call("find_user_id_by_email", {"email": MEI_EMAIL}, "t1"),
        call("get_user_details", {"user_id": "mei_davis_8935"}, "t2"),
        call("get_order_details", {"order_id": "#W2890441"}, "t3"),
        AIMessage(content="Return the water bottle ($54.04) to your credit card? Yes?"),
        # turn 2: the write pauses for the operator ($54.04 > $50 limit in this test)
        call("return_delivered_order_items", RETURN_BOTTLE, "t4"),
        # after approval: the write runs, then the agent replies
        AIMessage(content="Done. $54.04 will go back to your card."),
    ]
    helper = ScriptedHelper(
        messages=iter([]), intents=[["return"], ["other"]], confirmations=[True]
    )

    def factory(saver):
        return build_graph(
            saver, ScriptedModel(messages=iter(replies)), helper, approval_limit=50.0
        )

    with TestClient(create_app(graph_factory=factory, inbox=MemoryInbox())) as c:
        yield c


def test_customers_have_pending_and_delivered_orders(client):
    customers = client.get("/svc/api/customers").json()
    assert customers and customers[0]["has_large_order"]
    assert {"pending", "delivered"} <= {o["status"] for o in customers[0]["records"]}


def test_chat_pause_approve_and_resume(client):
    first = events(client.post("/svc/api/chat", json={"message": f"Return my bottle, {MEI_EMAIL}"}))
    thread_id = first[0]["thread_id"]
    assert {"step": "authenticate", "user_id": "mei_davis_8935", "type": "step"} in first
    assert first[-1]["type"] == "reply" and "54.04" in first[-1]["text"]

    second = events(client.post("/svc/api/chat", json={"thread_id": thread_id, "message": "yes"}))
    assert second[-1]["type"] == "waiting"
    assert second[-1]["request"]["refund"] == 54.04
    assert client.get(f"/svc/api/chat/{thread_id}").json()["waiting"]["tool"] == (
        "return_delivered_order_items"
    )
    # The customer cannot talk over a pending approval.
    blocked = client.post("/svc/api/chat", json={"thread_id": thread_id, "message": "hello?"})
    assert blocked.status_code == 409

    item = client.get("/svc/api/inbox").json()[0]
    assert item["status"] == "pending"
    decided = client.post(f"/svc/api/inbox/{item['id']}/decide", json={"approved": True}).json()
    assert decided["type"] == "reply" and "54.04" in decided["text"]
    assert any(s.get("step") == "execute" for s in decided["steps"])
    again = client.post(f"/svc/api/inbox/{item['id']}/decide", json={"approved": True})
    assert again.status_code == 409

    convo = client.get(f"/svc/api/chat/{thread_id}").json()
    assert convo["waiting"] is None
    assert convo["messages"][-1]["text"].startswith("Done.")


def test_password_is_required_when_set(client, monkeypatch):
    monkeypatch.setenv("DEMO_PASSWORD", "s3cret")
    assert client.get("/svc/api/health").status_code == 401
    assert client.get("/svc/api/health", auth=("demo", "s3cret")).status_code == 200


def test_airline_customers_and_client_ids(client):
    accounts = client.get("/svc/api/customers?client=airline").json()
    assert accounts[0]["user_id"] == "mia_li_3668"
    assert accounts[0]["login"] == "my user id is mia_li_3668"
    assert client.get("/svc/api/customers?client=bank").status_code == 404
    assert client.post("/svc/api/chat", json={"client": "bank", "message": "hi"}).status_code == 404


def test_client_of_thread_ids():
    from steward.api.app import client_of

    assert client_of("airline-3f9c") == "airline"
    assert client_of("3f9c") == "retail"
    assert client_of("bank-3f9c") == "retail"


def test_rate_limit_and_daily_budget(monkeypatch):
    from steward.api.limits import Limits, MemoryUsage, visitor_id

    monkeypatch.delenv("DATABASE_URL", raising=False)
    usage = MemoryUsage()
    replies = [AIMessage(content="Hello! How can I help?") for _ in range(5)]
    helper = ScriptedHelper(messages=iter([]), intents=[], confirmations=[])

    def factory(saver):
        return build_graph(saver, ScriptedModel(messages=iter(replies)), helper)

    limits = Limits(messages_per_hour=2, daily_budget_usd=1.0)
    app = create_app(graph_factory=factory, inbox=MemoryInbox(), usage=usage, limits=limits)
    with TestClient(app) as c:
        for _ in range(2):
            assert c.post("/svc/api/chat", json={"message": "hi"}).status_code == 200
        assert c.post("/svc/api/chat", json={"message": "hi"}).status_code == 429
        assert len(usage.rows) == 2
        # Another visitor, but the day's budget is spent.
        usage.record(visitor_id("10.0.0.9"), 5.0)
        other = c.post(
            "/svc/api/chat", json={"message": "hi"}, headers={"x-forwarded-for": "10.0.0.2"}
        )
        assert other.status_code == 503 and "budget" in other.json()["detail"]
