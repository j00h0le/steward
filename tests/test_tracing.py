"""Tracing hooks record the right observations, without a Langfuse server."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from tau2.data_model.message import ToolCall
from tau2.domains.retail.environment import get_environment

from steward import tracing


class FakeObservation:
    def __init__(self, record):
        self.record = record

    def update(self, **kwargs):
        self.record.update(kwargs)

    def score_trace(self, **kwargs):
        self.record.setdefault("scores", []).append(kwargs)


class FakeLangfuse:
    def __init__(self):
        self.observations = []

    @contextmanager
    def start_as_current_observation(self, **kwargs):
        record = dict(kwargs)
        self.observations.append(record)
        yield FakeObservation(record)


@pytest.fixture
def fake(monkeypatch):
    lf = FakeLangfuse()
    monkeypatch.setattr(tracing, "client", lambda: lf)
    return lf


def test_tool_calls_become_tool_observations(fake):
    env = get_environment()
    user = next(iter(env.tools.db.users.values()))
    get_response = tracing._trace_tool(type(env).get_response)

    ok = get_response(
        env, ToolCall(id="t1", name="find_user_id_by_email", arguments={"email": user.email})
    )
    bad = get_response(
        env, ToolCall(id="t2", name="get_order_details", arguments={"order_id": "#NOPE"})
    )

    first, second = fake.observations
    assert first["as_type"] == "tool" and first["name"] == "find_user_id_by_email"
    assert first["output"] == ok.content == user.user_id
    assert second["level"] == "ERROR" and bad.error


def test_model_calls_become_named_generations_with_usage(fake):
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    model_dump=lambda **_: {"role": "assistant", "content": "hi"}
                )
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=1200,
            completion_tokens=30,
            cache_read_input_tokens=1000,
            cache_creation_input_tokens=0,
        ),
    )
    completion = tracing._trace_completion(lambda **kwargs: response)

    def generate(call_name):  # stands in for tau2's generate(), which names the call
        return completion(
            model="anthropic/claude-haiku-5-5",
            max_tokens=4096,
            messages=[{"role": "user", "content": "hello"}],
        )

    assert generate("user_simulator_response") is response
    (obs,) = fake.observations
    assert obs["name"] == "simulate-customer"
    assert obs["as_type"] == "generation"
    assert obs["model"] == "claude-haiku-5-5"
    assert obs["usage_details"] == {"input": 1200, "output": 30, "cache_read_input_tokens": 1000}


def test_tracing_is_off_without_keys(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    tracing.client.cache_clear()
    assert tracing.client() is None
    assert tracing.langchain_callbacks() == []
    assert tracing.install.__wrapped__("r", "baseline", "en", "train") is False
