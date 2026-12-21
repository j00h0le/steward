"""steward-eval: run τ²-bench retail evals and print the results table."""

from __future__ import annotations

import json
from typing import Annotated

import typer

from steward.eval.runner import AGENTS, RESULTS_DIR

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.command()
def run(
    agent: Annotated[str, typer.Option(help=f"One of: {', '.join(AGENTS)}")] = "baseline",
    language: Annotated[str, typer.Option(help="en or ko")] = "en",
    split: Annotated[str, typer.Option(help="train (dev) or test (held out)")] = "train",
    num_tasks: Annotated[int | None, typer.Option(help="First N tasks of the split")] = None,
    task_id: Annotated[list[str] | None, typer.Option(help="Explicit task ids")] = None,
    trials: Annotated[int, typer.Option(help="Runs per task; 4 gives pass^4")] = 1,
    concurrency: Annotated[int, typer.Option(help="Simulations in parallel")] = 4,
    name: Annotated[str | None, typer.Option(help="Run name (default derived)")] = None,
) -> None:
    """Run one agent on the retail domain and save a summary to results/."""
    from steward.eval.runner import run as run_eval

    if agent not in AGENTS:
        raise typer.BadParameter(f"unknown agent {agent!r}; choose from {list(AGENTS)}")
    summary = run_eval(
        agent,
        language=language,
        split=split,
        num_tasks=num_tasks,
        task_ids=task_id,
        num_trials=trials,
        max_concurrency=concurrency,
        run_name=name,
    )
    shown = {k: v for k, v in summary.items() if k not in ("task_success", "profile")}
    typer.echo(json.dumps(shown, indent=2, ensure_ascii=False))


@app.command()
def report() -> None:
    """Print every saved summary as a Markdown table."""
    rows = [json.loads(p.read_text()) for p in sorted(RESULTS_DIR.glob("*.json"))]
    if not rows:
        typer.echo("No results yet. Run `steward-eval run` first.")
        raise typer.Exit()
    typer.echo(format_table(rows))


def format_table(rows: list[dict]) -> str:
    header = (
        "| Agent | Lang | Split | Tasks × trials | pass^1 | pass^4 | "
        "Agent $/task | Sim $/task | Sec/task | Infra errors |"
    )
    lines = [header, "|" + "---|" * 10]
    for r in rows:
        p4 = r.get("pass^4")
        lines.append(
            f"| {r['agent']} | {r['language']} | {r['split']} | "
            f"{r['tasks']} × {r['trials_per_task']} | {r['pass^1']:.3f} | "
            f"{'' if p4 is None else f'{p4:.3f}'} | {r['avg_agent_cost_usd']:.4f} | "
            f"{r['avg_user_sim_cost_usd']:.4f} | {r['avg_duration_s']:.0f} | {r['infra_errors']} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    app()
