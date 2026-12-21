"""Run τ²-bench retail simulations for one agent and write a small summary file.

Both agents run with the same RunProfile (models, judge, seed) so the numbers
compare. Full trajectories go to runs/ (gitignored); summaries go to results/.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from steward.settings import RunProfile

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNS_DIR = REPO_ROOT / "runs"
RESULTS_DIR = REPO_ROOT / "results"

AGENTS = {
    "baseline": "llm_agent",  # τ²-bench's built-in tool-calling agent
    "langgraph": "langgraph_agent",  # our LangGraph graph (week 1: no guard yet)
}


def configure_tau2(profile: RunProfile) -> None:
    """Register our agent and point the NL-assertion judge at the helper model.

    τ²-bench pins its NL-assertion judge to an OpenAI model in a module constant;
    we swap it so a run needs only an Anthropic key. Results record the judge used.
    """
    from tau2.evaluator import evaluator_nl_assertions as nl
    from tau2.registry import registry

    from steward import tracing
    from steward.agents.langgraph_agent import create_langgraph_agent

    tracing.enable_litellm_tracing()

    if "langgraph_agent" not in registry.get_agents():
        registry.register_agent_factory(create_langgraph_agent, "langgraph_agent")
    nl.DEFAULT_LLM_NL_ASSERTIONS = profile.judge_model
    nl.DEFAULT_LLM_NL_ASSERTIONS_ARGS = dict(profile.judge_llm_args)


def build_config(
    agent: str,
    profile: RunProfile,
    *,
    language: str = "en",
    task_ids: list[str] | None = None,
    num_trials: int = 1,
    max_concurrency: int = 4,
    run_name: str,
):
    from tau2.data_model.semantic_communication import (
        CommunicateScoring,
        SemanticCommunicateSettings,
    )
    from tau2.data_model.simulation import TextRunConfig

    return TextRunConfig(
        domain="retail",
        agent=AGENTS[agent],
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


def select_task_ids(language: str, split: str, num_tasks: int | None = None) -> list[str]:
    """Task ids for one language and τ²-bench split ('train' = dev, 'test' = held out).

    Localized task sets only publish the 'base' split, so the English train/test
    split is applied through the shared id prefix.
    """
    from tau2.runner.batch import _load_run_tasks

    split_ids = set(_retail_split()[split])
    config = build_config("baseline", RunProfile(), language=language, run_name="_select")
    ids = [t.id for t in _load_run_tasks(config) if base_task_id(t.id) in split_ids]
    ids.sort(key=lambda i: int(base_task_id(i)))
    return ids[:num_tasks] if num_tasks else ids


def _retail_split() -> dict[str, list[str]]:
    from tau2.domains.retail.environment import get_tasks_split

    return get_tasks_split()


def pass_hat_k(num_trials: int, successes: int, k: int) -> float:
    """τ-bench's pass^k: chance that k trials drawn from n all succeed."""
    if num_trials < k:
        return float("nan")
    return math.comb(successes, k) / math.comb(num_trials, k)


def summarize(results, *, agent: str, language: str, split: str, profile: RunProfile) -> dict:
    """Reduce a tau2 Results object to the numbers the case study reports."""
    by_task: dict[str, list[float]] = defaultdict(list)
    costs, user_costs, durations, infra_errors = [], [], [], 0
    for sim in results.simulations:
        reward = sim.reward_info.reward if sim.reward_info else 0.0
        if sim.termination_reason.value == "infrastructure_error":
            infra_errors += 1
        by_task[base_task_id(sim.task_id)].append(1.0 if abs(reward - 1.0) < 1e-6 else 0.0)
        costs.append(sim.agent_cost or 0.0)
        user_costs.append(sim.user_cost or 0.0)
        durations.append(sim.duration)

    trials = min((len(v) for v in by_task.values()), default=0)
    pass_k = {}
    for k in range(1, trials + 1):
        scores = [pass_hat_k(len(v), int(sum(v)), k) for v in by_task.values()]
        pass_k[f"pass^{k}"] = round(sum(scores) / len(scores), 4)

    n = len(results.simulations) or 1
    return {
        "agent": agent,
        "language": language,
        "split": split,
        "tasks": len(by_task),
        "trials_per_task": trials,
        "simulations": len(results.simulations),
        **pass_k,
        "avg_agent_cost_usd": round(sum(costs) / n, 5),
        "avg_user_sim_cost_usd": round(sum(user_costs) / n, 5),
        "avg_duration_s": round(sum(durations) / n, 1),
        "infra_errors": infra_errors,
        "task_success": {t: v for t, v in sorted(by_task.items(), key=lambda x: int(x[0]))},
        "profile": asdict(profile),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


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
) -> dict:
    from tau2.runner import run_domain

    profile = profile or RunProfile()
    configure_tau2(profile)
    run_name = run_name or f"{agent}-{language}-{split}-{num_tasks or 'all'}x{num_trials}"
    task_ids = task_ids or select_task_ids(language, split, num_tasks)
    config = build_config(
        agent,
        profile,
        language=language,
        task_ids=task_ids,
        num_trials=num_trials,
        max_concurrency=max_concurrency,
        run_name=run_name,
    )
    results = run_domain(config)
    summary = summarize(results, agent=agent, language=language, split=split, profile=profile)
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{run_name}.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    summary["summary_path"] = str(out)
    return summary
