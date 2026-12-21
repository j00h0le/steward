"""Langfuse tracing for eval runs, switched on when the Langfuse keys are in .env.

One trace per simulated conversation (one τ-bench task attempt):

    run-retail-task                agent       input: the customer's reason for contacting
    ├─ generate-agent-reply        generation  every model call of the agent (baseline: litellm;
    │                                          LangGraph agent: its graph via the LangChain handler)
    ├─ get_order_details, ...      tool        each shop tool the agent called, with its result
    ├─ simulate-customer           generation  the simulated customer (Haiku)
    └─ grade-nl-assertions, ...    generation  the judges
    scores: task_success (the τ-bench reward), db_match, assertions_met

All traces of one eval run share a session id (the run name), so a run reads as a
list of conversations. Tags carry agent and language for filtering; task id, trial
and split are metadata. Traces use the "eval" environment so they never mix with
the demo's later. The shop data is synthetic (τ-bench), so nothing is masked.

τ-bench calls models through litellm inside its own code, so the hooks below wrap
three of its functions (run one task, call a model, run a tool) instead of editing
the vendored package.
"""

from __future__ import annotations

import inspect
import os
import random
from contextvars import ContextVar
from functools import cache, partial, wraps
from typing import Any

from opentelemetry.sdk.trace.id_generator import RandomIdGenerator

import steward.settings  # noqa: F401  (loads .env before Langfuse reads it)

# tau2's call_name -> stable, verb-first observation name
GENERATION_NAMES = {
    "agent_response": "generate-agent-reply",
    "user_simulator_response": "simulate-customer",
    "nl_assertions_eval": "grade-nl-assertions",
    "communicate_info_eval": "grade-communicated-info",
    "classify_authentication": "classify-authentication",
}


def enabled() -> bool:
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


class UnseededIdGenerator(RandomIdGenerator):
    """Trace ids from the OS, not from `random`.

    τ-bench calls random.seed() before every run and OpenTelemetry's default
    generator uses that same global state, so every run would reuse the same trace
    ids and pile up in one trace.
    """

    _random = random.SystemRandom()

    def generate_span_id(self) -> int:
        return self._random.randrange(1, 2**64)

    def generate_trace_id(self) -> int:
        return self._random.randrange(1, 2**128)


def should_export(span) -> bool:
    """Drop the Anthropic SDK's own spans: they repeat calls we already record."""
    from langfuse.span_filter import is_default_export_span

    scope = span.instrumentation_scope
    if scope and scope.name.startswith("com.anthropic."):
        return False
    return is_default_export_span(span)


@cache
def client():
    """The Langfuse client, or None when tracing is off."""
    if not enabled():
        return None
    # LANGFUSE_HOST is the older name; the SDK prefers LANGFUSE_BASE_URL.
    if os.getenv("LANGFUSE_HOST") and not os.getenv("LANGFUSE_BASE_URL"):
        os.environ["LANGFUSE_BASE_URL"] = os.environ["LANGFUSE_HOST"]
    os.environ.setdefault("LANGFUSE_TRACING_ENVIRONMENT", "eval")
    from langfuse import Langfuse

    return Langfuse(id_generator=UnseededIdGenerator(), should_export_span=should_export)


def langchain_callbacks() -> list:
    """Callbacks for graph.invoke(config={"callbacks": ...}); empty when tracing is off."""
    if client() is None:
        return []
    from langfuse.langchain import CallbackHandler

    class Handler(CallbackHandler):
        def on_llm_end(self, response, **kwargs):
            return super().on_llm_end(without_cache_tiers(response), **kwargs)

    return [Handler()]


def without_cache_tiers(response):
    """Drop Anthropic's per-tier cache breakdown from a LangChain LLMResult.

    Langfuse's handler adds it on top of cache_creation_input_tokens, which counts
    those tokens twice.
    """
    response = response.model_copy(deep=True)  # the agent keeps using the original
    holders = [response.llm_output or {}]
    for generation in (g for batch in response.generations for g in batch):
        holders.append(getattr(getattr(generation, "message", None), "response_metadata", {}))
    for holder in holders:
        usage = holder.get("usage")
        if isinstance(usage, dict):
            holder["usage"] = {k: v for k, v in usage.items() if k != "cache_creation"}
    return response


def flush() -> None:
    if (lf := client()) is not None:
        lf.flush()


# --- hooks into τ-bench --------------------------------------------------------


@cache
def install(run_name: str, agent: str, language: str, split: str) -> bool:
    """Wrap τ-bench's task runner, model calls and tool calls. Idempotent per run."""
    if client() is None:
        return False
    import tau2.runner.batch as batch
    import tau2.utils.llm_utils as llm_utils
    from tau2.environment.environment import Environment

    trace_task = partial(
        _trace_task, run_name=run_name, agent=agent, language=language, split=split
    )
    _hook(batch, "run_single_task", trace_task)
    _hook(llm_utils, "completion", _trace_completion)
    _hook(Environment, "get_response", _trace_tool)
    _hook(Environment, "set_state", _mark_replay)
    return True


def _hook(owner, name: str, wrap) -> None:
    """Replace owner.name with wrap(original), at most one layer deep.

    The original is kept in our own attribute, not read from __wrapped__:
    litellm.completion is itself a decorated function, and unwrapping it would
    remove litellm's setup and break every model call.
    """
    current = getattr(owner, name)
    original = getattr(current, "_untraced", current)
    hooked = wrap(original)
    hooked._untraced = original
    setattr(owner, name, hooked)


def _trace_task(run_single_task, *, run_name: str, agent: str, language: str, split: str):
    from langfuse import propagate_attributes

    @wraps(run_single_task)
    def wrapped(config, task, *args, **kwargs):
        lf = client()
        scenario = task.user_scenario.instructions
        reason = getattr(scenario, "reason_for_call", None) or str(scenario)
        with (
            propagate_attributes(
                session_id=run_name,
                trace_name="run-retail-task",
                tags=[f"agent:{agent}", f"lang:{language}"],
                metadata={
                    "run": run_name,
                    "agent": agent,
                    "language": language,
                    "split": split,
                    "task_id": str(task.id),
                    "seed": str(kwargs.get("seed")),
                },
            ),
            lf.start_as_current_observation(
                name="run-retail-task",
                as_type="agent",
                input=reason,
                metadata={"user_scenario": str(scenario)},
            ) as root,
        ):
            simulation = run_single_task(config, task, *args, **kwargs)
            reward_info = simulation.reward_info
            reward = reward_info.reward if reward_info else None
            root.update(
                output={
                    "reward": reward,
                    "termination": simulation.termination_reason.value,
                    "final_agent_message": _last_text(simulation.messages, "assistant"),
                }
            )
            if reward is not None:
                _score(root, "task_success", reward)
            db_check = getattr(reward_info, "db_check", None) if reward_info else None
            if db_check is not None:
                _score(root, "db_match", bool(db_check.db_match))
            assertions = getattr(reward_info, "nl_assertions", None) if reward_info else None
            if assertions:
                unmet = [f"{a.nl_assertion} ({a.justification})" for a in assertions if not a.met]
                _score(root, "assertions_met", not unmet, comment="\n".join(unmet) or None)
        return simulation

    return wrapped


def _score(root, name: str, value: float, comment: str | None = None) -> None:
    """Score a trace, with an id of its own.

    Langfuse's default score ids also come from `random`, which τ-bench reseeds,
    so a new run would overwrite the scores of an earlier one.
    """
    root.score_trace(
        name=name,
        value=float(value),
        data_type="NUMERIC",
        comment=comment,
        score_id=f"{root.trace_id}-{name}",
    )


def _trace_completion(completion):
    """Record every litellm call as a generation (timing, messages, usage, cost)."""

    @wraps(completion)
    def wrapped(*args, **kwargs):
        lf = client()
        if lf is None:
            return completion(*args, **kwargs)
        # tau2's generate() is the only caller; it names the purpose in call_name.
        caller = inspect.currentframe().f_back
        call_name = caller.f_locals.get("call_name") if caller else None
        model = str(kwargs.get("model", ""))
        params = {
            k: v
            for k, v in kwargs.items()
            if k in ("max_tokens", "thinking", "temperature", "tool_choice")
        }
        tools = [t["function"]["name"] for t in kwargs.get("tools") or []]
        with lf.start_as_current_observation(
            name=GENERATION_NAMES.get(call_name, call_name or "call-model"),
            as_type="generation",
            input=kwargs.get("messages"),
            model=model.split("/")[-1],
            model_parameters={k: str(v) for k, v in params.items()},
            metadata={"tools": tools} if tools else None,
        ) as generation:
            response = completion(*args, **kwargs)
            generation.update(
                output=response.choices[0].message.model_dump(exclude_none=True),
                usage_details=_usage(response),
                cost_details=_cost(response),
            )
            return response

    return wrapped


# True while τ-bench rebuilds a database by replaying a finished conversation.
_replaying: ContextVar[bool] = ContextVar("replaying", default=False)


def _mark_replay(set_state):
    """The scorer replays every tool call through set_state; those are not agent actions."""

    @wraps(set_state)
    def wrapped(*args, **kwargs):
        token = _replaying.set(True)
        try:
            return set_state(*args, **kwargs)
        finally:
            _replaying.reset(token)

    return wrapped


def _trace_tool(get_response):
    @wraps(get_response)
    def wrapped(self, message, *args, **kwargs):
        lf = client()
        if lf is None or _replaying.get():
            return get_response(self, message, *args, **kwargs)
        with lf.start_as_current_observation(
            name=message.name,
            as_type="tool",
            input=message.arguments,
            metadata={"tool_call_id": message.id, "requestor": message.requestor},
        ) as tool:
            result = get_response(self, message, *args, **kwargs)
            tool.update(
                output=result.content,
                level="ERROR" if result.error else None,
                status_message=result.content if result.error else None,
            )
            return result

    return wrapped


def _usage(response) -> dict[str, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    cache_read = getattr(usage, "cache_read_input_tokens", None) or 0
    cache_write = getattr(usage, "cache_creation_input_tokens", None) or 0
    # litellm's prompt_tokens include cached tokens; Langfuse sums the buckets.
    uncached = max((usage.prompt_tokens or 0) - cache_read - cache_write, 0)
    out = {"input": uncached, "output": usage.completion_tokens or 0}
    if cache_read:
        out["cache_read_input_tokens"] = cache_read
    if cache_write:
        out["cache_creation_input_tokens"] = cache_write
    return out


def _cost(response) -> dict[str, float] | None:
    try:
        import litellm

        return {"total": float(litellm.completion_cost(completion_response=response))}
    except Exception:  # unknown price: let Langfuse price it from usage
        return None


def _last_text(messages: list[Any] | None, role: str) -> str | None:
    for message in reversed(messages or []):
        if getattr(message, "role", None) == role and getattr(message, "content", None):
            return message.content
    return None
