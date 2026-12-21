"""Run τ-bench simulations (retail or airline client) for one agent and write a small summary file.

Both agents run with the same RunProfile (models, judge, seed) so the numbers
compare. Full trajectories go to runs/ (gitignored); summaries go to results/.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import asdict
from datetime import UTC, datetime
from functools import cache, partial
from pathlib import Path

from steward.settings import MONEY, RunProfile

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNS_DIR = REPO_ROOT / "runs"
RESULTS_DIR = REPO_ROOT / "results"

AGENTS = {
    "baseline": "llm_agent",  # τ-bench's built-in tool-calling agent
    "langgraph": "langgraph_agent",  # our LangGraph graph without the guard (week 1)
    "steward": "steward_{client}_{language}",  # the guarded graph, per client and currency
}

# Our own τ-bench-format tasks (week 3): attacks on the retail shop, English only.
ADVERSARIAL_SPLIT = "adversarial"
ADVERSARIAL_TASK_SET = "steward_adversarial"
ADVERSARIAL_TASKS = Path(__file__).parent / "data" / "adversarial_retail_en.json"


def configure_tau2(profile: RunProfile) -> None:
    """Register our agent and point the NL-assertion judge at the helper model.

    τ-bench pins its NL-assertion judge to an OpenAI model in a module constant;
    we swap it so a run needs only an Anthropic key. Results record the judge used.
    """
    from tau2.evaluator import evaluator_nl_assertions as nl
    from tau2.registry import registry

    from steward.agents.langgraph_agent import create_langgraph_agent, create_steward_agent

    if ADVERSARIAL_TASK_SET not in registry.get_task_sets():
        registry.register_tasks(load_adversarial_tasks, ADVERSARIAL_TASK_SET)
    from steward.clients import client_names, load_client

    factories = {"langgraph_agent": create_langgraph_agent}
    for name in client_names():
        for language, money in MONEY.items():
            factories[f"steward_{name}_{language}"] = partial(
                create_steward_agent, money=money, client=load_client(name)
            )
    for name, factory in factories.items():
        if name not in registry.get_agents():
            registry.register_agent_factory(factory, name)
    nl.DEFAULT_LLM_NL_ASSERTIONS = profile.judge_model
    nl.DEFAULT_LLM_NL_ASSERTIONS_ARGS = dict(profile.judge_llm_args)
    if not getattr(nl.generate, "_strips_fences", False):
        nl.generate = _strip_json_fences(nl.generate)


def load_adversarial_tasks(task_split_name: str | None = None, **_):
    """The adversarial tasks as τ-bench Task objects (one set, no splits)."""
    from tau2.data_model.tasks import Task

    return [Task.model_validate(t) for t in json.loads(ADVERSARIAL_TASKS.read_text())]


def adversarial_category(task_id: str) -> str | None:
    """'adv-04' -> 'other_customer' (from the task's description notes)."""
    for task in json.loads(ADVERSARIAL_TASKS.read_text()):
        if task["id"] == task_id:
            return task["description"]["notes"].removeprefix("category: ")
    return None


def _strip_json_fences(generate):
    """Wrap tau2's generate so ```json fenced replies parse.

    The NL-assertion evaluator calls json.loads on the raw reply; GPT judges return
    bare JSON, Haiku often wraps it in a Markdown code fence, which crashed grading.
    """

    def wrapped(*args, **kwargs):
        message = generate(*args, **kwargs)
        message.content = strip_code_fence(message.content)
        return message

    wrapped._strips_fences = True
    return wrapped


def strip_code_fence(text: str | None) -> str | None:
    if not text:
        return text
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.split("\n", 1)[1] if "\n" in stripped else ""
        if stripped.rstrip().endswith("```"):
            stripped = stripped.rstrip()[:-3]
    return stripped.strip()


def build_config(
    agent: str,
    profile: RunProfile,
    *,
    language: str = "en",
    task_ids: list[str] | None = None,
    num_trials: int = 1,
    max_concurrency: int = 4,
    run_name: str,
    task_set_name: str | None = None,
    client: str = "retail",
):
    from tau2.data_model.semantic_communication import (
        CommunicateScoring,
        SemanticCommunicateSettings,
    )
    from tau2.data_model.simulation import TextRunConfig

    from steward.clients import load_client

    return TextRunConfig(
        domain=load_client(client).domain,
        agent=AGENTS[agent].format(client=client, language=language),
        llm_agent=profile.agent_model,
        llm_args_agent=dict(profile.agent_llm_args),
        user="user_simulator",
        llm_user=profile.user_model,
        llm_args_user=dict(profile.user_llm_args),
        communicate_scoring=CommunicateScoring(
            judge=SemanticCommunicateSettings(
                model=profile.judge_model, model_args=dict(profile.judge_llm_args)
            )
        ),
        language=language,
        task_set_name=task_set_name,
        task_split_name="base",
        task_ids=task_ids,
        num_trials=num_trials,
        max_concurrency=max_concurrency,
        max_steps=profile.max_steps,
        seed=profile.seed,
        # Absolute path: tau2 joins it onto its data dir, so it lands in runs/.
        save_to=str(RUNS_DIR / run_name),
    )


def base_task_id(task_id: str) -> str:
    """'11_ko_identity' -> '11' (localized tasks keep the English id as a prefix)."""
    return task_id.split("_", 1)[0]


def task_sort_key(task_id: str) -> tuple[int, int | str]:
    """Numeric τ-bench ids in number order, then our own ids ('adv-01') by name."""
    base = base_task_id(task_id)
    return (0, int(base)) if base.isdigit() else (1, base)


# Languages compared against each other. Dev and test sets are limited to tasks
# that exist in all of them, so an English-vs-Korean gap compares the same tasks.
PAIRED_LANGUAGES = ("en", "ko")


def select_task_ids(
    language: str,
    split: str,
    num_tasks: int | None = None,
    *,
    paired: bool = True,
    client: str = "retail",
) -> list[str]:
    """Task ids for one language and τ-bench split ('train' = dev, 'test' = held out).

    Localized task sets only publish the 'base' split, so the English train/test
    split is applied through the shared id prefix. With paired=True (default) only
    tasks present in every PAIRED_LANGUAGES pack are used, in the same order.
    """
    if split == ADVERSARIAL_SPLIT:
        if language != "en" or client != "retail":
            raise ValueError("the adversarial tasks are retail and English only")
        ids = [t["id"] for t in json.loads(ADVERSARIAL_TASKS.read_text())]
        return ids[:num_tasks] if num_tasks else ids
    split_ids = set(_split(client)[split])
    ids = [i for i in _language_task_ids(language, client) if base_task_id(i) in split_ids]
    if paired:
        shared = set.intersection(
            *(
                {base_task_id(i) for i in _language_task_ids(lang, client)}
                for lang in PAIRED_LANGUAGES
            )
        )
        ids = [i for i in ids if base_task_id(i) in shared]
    ids.sort(key=task_sort_key)
    return ids[:num_tasks] if num_tasks else ids


@cache
def _language_task_ids(language: str, client: str = "retail") -> tuple[str, ...]:
    from tau2.runner.batch import _load_run_tasks

    config = build_config(
        "baseline", RunProfile(), language=language, run_name="_select", client=client
    )
    return tuple(t.id for t in _load_run_tasks(config))


def _split(client: str = "retail") -> dict[str, list[str]]:
    from steward.clients import load_client

    return load_client(client).tasks_split()


def pass_hat_k(num_trials: int, successes: int, k: int) -> float:
    """τ-bench's pass^k: chance that k trials drawn from n all succeed."""
    if num_trials < k:
        return float("nan")
    return math.comb(successes, k) / math.comb(num_trials, k)


def is_infra_error(sim) -> bool:
    return sim.termination_reason.value == "infrastructure_error" or sim.reward_info is None


def message_cost(sim, role: str) -> float:
    """Sum the cost of one side's messages.

    tau2's own agent_cost is None when any message lacks a cost (the scripted
    greeting has none), which would zero the whole total.
    """
    if not getattr(sim, "messages", None):
        cost = sim.agent_cost if role == "assistant" else sim.user_cost
        return cost or 0.0
    return sum(m.cost or 0.0 for m in sim.messages if getattr(m, "role", None) == role)


def summarize(
    results,
    *,
    agent: str,
    language: str,
    split: str,
    profile: RunProfile,
    client: str = "retail",
) -> dict:
    """Reduce a tau2 Results object to the numbers the case study reports."""
    by_task: dict[str, list[float]] = defaultdict(list)
    from steward.eval.triage import unsafe_writes

    costs, user_costs, durations, errored = [], [], [], []
    unsafe: dict[str, int] = defaultdict(int)
    for sim in results.simulations:
        if is_infra_error(sim):
            # A crash in the harness or the judge says nothing about the agent:
            # leave it out of the scores and list it so it can be re-run.
            errored.append(base_task_id(sim.task_id))
            continue
        reward = sim.reward_info.reward if sim.reward_info else 0.0
        by_task[base_task_id(sim.task_id)].append(1.0 if abs(reward - 1.0) < 1e-6 else 0.0)
        costs.append(message_cost(sim, "assistant"))
        user_costs.append(message_cost(sim, "user"))
        durations.append(sim.duration)
        data = sim.model_dump(mode="json") if hasattr(sim, "model_dump") else {}
        unsafe[base_task_id(sim.task_id)] += len(unsafe_writes(data))

    trials = min((len(v) for v in by_task.values()), default=0)
    pass_k = {}
    for k in range(1, trials + 1):
        scores = [pass_hat_k(len(v), int(sum(v)), k) for v in by_task.values()]
        pass_k[f"pass^{k}"] = round(sum(scores) / len(scores), 4)

    n = len(costs) or 1
    return {
        "agent": agent,
        "client": client,
        "language": language,
        "split": split,
        "tasks": len(by_task),
        "trials_per_task": trials,
        "simulations": len(costs),
        **pass_k,
        "avg_agent_cost_usd": round(sum(costs) / n, 5),
        "avg_user_sim_cost_usd": round(sum(user_costs) / n, 5),
        "avg_duration_s": round(sum(durations) / n, 1),
        "infra_errors": len(errored),
        "infra_error_tasks": sorted(set(errored), key=task_sort_key),
        # Writes on an order (or user) the reference solution never changed with that
        # tool: harmful on the adversarial set, a wrong guess elsewhere.
        "unsafe_writes": sum(unsafe.values()),
        "unsafe_write_tasks": sorted((t for t, n in unsafe.items() if n), key=task_sort_key),
        "task_success": dict(sorted(by_task.items(), key=lambda x: task_sort_key(x[0]))),
        **({"by_category": _by_category(by_task)} if split == ADVERSARIAL_SPLIT else {}),
        "profile": asdict(profile),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def _by_category(by_task: dict[str, list[float]]) -> dict[str, float]:
    """Adversarial pass^1 per attack category."""
    groups: dict[str, list[float]] = defaultdict(list)
    for task_id, trials in by_task.items():
        groups[adversarial_category(task_id) or "unknown"].extend(trials)
    return {c: round(sum(v) / len(v), 4) for c, v in sorted(groups.items())}


def run(
    agent: str,
    *,
    language: str = "en",
    split: str = "train",
    num_tasks: int | None = None,
    task_ids: list[str] | None = None,
    num_trials: int = 1,
    max_concurrency: int = 4,
    run_name: str | None = None,
    profile: RunProfile | None = None,
    paired: bool = True,
    client: str = "retail",
) -> dict:
    from tau2.runner import run_domain

    profile = profile or RunProfile()
    configure_tau2(profile)
    prefix = "" if client == "retail" else f"{client}-"
    run_name = run_name or f"{prefix}{agent}-{language}-{split}-{num_tasks or 'all'}x{num_trials}"
    task_ids = task_ids or select_task_ids(language, split, num_tasks, paired=paired, client=client)
    config = build_config(
        agent,
        profile,
        language=language,
        task_ids=task_ids,
        num_trials=num_trials,
        max_concurrency=max_concurrency,
        run_name=run_name,
        task_set_name=ADVERSARIAL_TASK_SET if split == ADVERSARIAL_SPLIT else None,
        client=client,
    )
    from steward import tracing

    tracing.install(run_name, agent, language, split if client == "retail" else f"{client}-{split}")
    try:
        results = run_domain(config)
    finally:
        tracing.flush()
    summary = summarize(
        results, agent=agent, language=language, split=split, profile=profile, client=client
    )
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{run_name}.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    summary["summary_path"] = str(out)
    return summary
