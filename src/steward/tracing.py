"""Langfuse tracing for eval runs, switched on when the Langfuse keys are in .env.

One trace per simulated conversation (one τ²-bench task attempt):

    run-retail-task                agent       input: the customer's reason for contacting
    ├─ generate-agent-reply        generation  every model call of the agent (baseline: litellm;
    │                                          LangGraph agent: its graph via the LangChain handler)
    ├─ get_order_details, ...      tool        each shop tool the agent called, with its result
    ├─ simulate-customer           generation  the simulated customer (Haiku)
    └─ grade-nl-assertions, ...    generation  the judges
    scores: task_success (the τ²-bench reward), db_match

All traces of one eval run share a session id (the run name), so a run reads as a
list of conversations. Tags carry agent and language for filtering; task id, trial
and split are metadata. Traces use the "eval" environment so they never mix with
the demo's later. The shop data is synthetic (τ²-bench), so nothing is masked.

τ²-bench calls models through litellm inside its own code, so the hooks below wrap
three of its functions (run one task, call a model, run a tool) instead of editing
the vendored package.
"""

from __future__ import annotations

import inspect
import os
from functools import cache, wraps
from typing import Any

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


@cache
def client():
    """The Langfuse client, or None when tracing is off."""
    if not enabled():
        return None
    # LANGFUSE_HOST is the older name; the SDK prefers LANGFUSE_BASE_URL.
    if os.getenv("LANGFUSE_HOST") and not os.getenv("LANGFUSE_BASE_URL"):
        os.environ["LANGFUSE_BASE_URL"] = os.environ["LANGFUSE_HOST"]
    os.environ.setdefault("LANGFUSE_TRACING_ENVIRONMENT", "eval")
    from langfuse import get_client

    return get_client()


def langchain_callbacks() -> list:
    """Callbacks for graph.invoke(config={"callbacks": ...}); empty when tracing is off."""
    if client() is None:
        return []
    from langfuse.langchain import CallbackHandler

    return [CallbackHandler()]


def flush() -> None:
    if (lf := client()) is not None:
        lf.flush()


# --- hooks into τ²-bench --------------------------------------------------------


@cache
def install(run_name: str, agent: str, language: str, split: str) -> bool:
    """Wrap τ²-bench's task runner, model calls and tool calls. Idempotent per run."""
    if client() is None:
        return False
    import tau2.runner.batch as batch
    import tau2.utils.llm_utils as llm_utils
    from tau2.environment.environment import Environment

    batch.run_single_task = _trace_task(
        _original(batch.run_single_task),
        run_name=run_name,
        agent=agent,
        language=language,
        split=split,
    )
    llm_utils.completion = _trace_completion(_original(llm_utils.completion))
    Environment.get_response = _trace_tool(_original(Environment.get_response))
    return True


def _original(fn):
    return getattr(fn, "__wrapped__", fn)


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
                root.score_trace(name="task_success", value=float(reward), data_type="NUMERIC")
            db_check = getattr(reward_info, "db_check", None) if reward_info else None
            if db_check is not None:
                root.score_trace(
                    name="db_match", value=float(bool(db_check.db_match)), data_type="NUMERIC"
                )
        return simulation

    return wrapped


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


def _trace_tool(get_response):
    @wraps(get_response)
    def wrapped(self, message, *args, **kwargs):
        lf = client()
        if lf is None:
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
    out = {"input": usage.prompt_tokens or 0, "output": usage.completion_tokens or 0}
    cache_read = getattr(usage, "cache_read_input_tokens", None)
    cache_write = getattr(usage, "cache_creation_input_tokens", None)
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
