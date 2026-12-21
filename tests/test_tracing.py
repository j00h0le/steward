"""Tracing hooks record the right observations, without a Langfuse server."""

import functools
import random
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


def test_hooks_keep_the_originals_own_decorators():
    @functools.wraps(len)
    def decorated(x):  # like litellm.completion, already wrapped by its library
        return "decorated"

    owner = SimpleNamespace(fn=decorated)
    for _ in range(2):  # hooking twice must not stack
        tracing._hook(owner, "fn", lambda fn: functools.partial(fn))
    assert owner.fn("x") == "decorated"
    assert owner.fn._untraced is decorated


def test_scorer_replays_are_not_recorded(fake):
    env = get_environment()
    get_response = tracing._trace_tool(type(env).get_response)
    call = ToolCall(id="t1", name="list_all_product_types", arguments={})
    tracing._mark_replay(lambda: get_response(env, call))()
    assert fake.observations == []
    get_response(env, call)
    assert len(fake.observations) == 1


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
    assert obs["usage_details"] == {"input": 200, "output": 30, "cache_read_input_tokens": 1000}


def test_tracing_is_off_without_keys(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    tracing.client.cache_clear()
    assert tracing.client() is None
    assert tracing.langchain_callbacks() == []
    assert tracing.install.__wrapped__("r", "baseline", "en", "train") is False


def test_trace_ids_differ_when_tau2_reseeds_random():
    ids = set()
    for _ in range(2):
        random.seed(300)
        generator = tracing.UnseededIdGenerator()
        ids |= {generator.generate_trace_id(), generator.generate_span_id()}
    assert len(ids) == 4


def test_score_ids_come_from_the_trace():
    sent = []
    for trace_id in ("a" * 32, "b" * 32):
        root = SimpleNamespace(trace_id=trace_id, score_trace=lambda **kw: sent.append(kw))
        tracing._score(root, "task_success", 1.0)
        tracing._score(root, "db_match", 1.0)
    assert len({kw["score_id"] for kw in sent}) == 4


def test_anthropic_sdk_spans_are_not_exported():
    from opentelemetry.sdk.trace import TracerProvider

    provider = TracerProvider()
    span = provider.get_tracer("com.anthropic.sdk.python").start_span(
        "anthropic.messages.create", attributes={"gen_ai.system": "anthropic"}
    )
    assert not tracing.should_export(span)


def test_langchain_cached_tokens_are_counted_once():
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, LLMResult
    from langfuse.langchain.CallbackHandler import _parse_usage

    usage = {
        "input_tokens": 4,
        "output_tokens": 40,
        "cache_creation_input_tokens": 6695,
        "cache_creation": {"ephemeral_5m_input_tokens": 6695, "ephemeral_1h_input_tokens": 0},
    }
    message = AIMessage(content="hi", response_metadata={"usage": usage})
    result = LLMResult(
        generations=[[ChatGeneration(message=message)]], llm_output={"usage": dict(usage)}
    )
    counted = _parse_usage(tracing.without_cache_tiers(result))
    assert counted == {"input": 4, "output": 40, "cache_creation_input_tokens": 6695}
    assert "cache_creation" in message.response_metadata["usage"]  # original untouched
