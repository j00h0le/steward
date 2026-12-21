"""steward-eval: run τ-bench evals (retail or airline client) and print the results table."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from steward.eval.runner import AGENTS, RESULTS_DIR, RUNS_DIR

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.command()
def run(
    agent: Annotated[str, typer.Option(help=f"One of: {', '.join(AGENTS)}")] = "baseline",
    client: Annotated[
        str, typer.Option(help="retail (client #1) or airline (client #2)")
    ] = "retail",
    language: Annotated[str, typer.Option(help="en or ko")] = "en",
    split: Annotated[
        str, typer.Option(help="train (dev), test (held out) or adversarial (ours, English)")
    ] = "train",
    num_tasks: Annotated[int | None, typer.Option(help="First N tasks of the split")] = None,
    task_id: Annotated[list[str] | None, typer.Option(help="Explicit task ids")] = None,
    trials: Annotated[int, typer.Option(help="Runs per task; 4 gives pass^4")] = 1,
    concurrency: Annotated[int, typer.Option(help="Simulations in parallel")] = 4,
    name: Annotated[str | None, typer.Option(help="Run name (default derived)")] = None,
    paired: Annotated[
        bool, typer.Option(help="Only tasks in both English and Korean (--no-paired: all)")
    ] = True,
    min_pass: Annotated[
        float | None, typer.Option(help="Exit with an error if pass^1 is below this (CI)")
    ] = None,
) -> None:
    """Run one agent on one client's τ-bench domain and save a summary to results/."""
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
        paired=paired,
        client=client,
    )
    shown = {k: v for k, v in summary.items() if k not in ("task_success", "profile")}
    typer.echo(json.dumps(shown, indent=2, ensure_ascii=False))
    if summary["infra_errors"]:
        typer.echo(f"{summary['infra_errors']} simulations crashed in the harness.", err=True)
        raise typer.Exit(1)
    if min_pass is not None and summary["pass^1"] < min_pass:
        typer.echo(f"pass^1 {summary['pass^1']:.3f} is below {min_pass:.3f}.", err=True)
        raise typer.Exit(1)


@app.command()
def triage(
    runs: Annotated[list[str], typer.Argument(help="Run names in runs/ (or paths)")],
    save: Annotated[bool, typer.Option(help="Also write results/triage-<run>.json")] = False,
    recount: Annotated[
        bool, typer.Option(help="Recompute unsafe_writes in results/<run>.json from the run")
    ] = False,
) -> None:
    """Group a run's failed simulations by root cause and print a table."""
    from steward.eval.triage import format_triage, load_simulations, recount_unsafe
    from steward.eval.triage import triage as triage_sims

    for run_name in runs:
        path = Path(run_name)
        if not path.exists():
            path = RUNS_DIR / run_name
        sims = load_simulations(path)
        report = triage_sims(sims)
        typer.echo(format_triage(report, path.name) + "\n")
        if save:
            out = RESULTS_DIR / "triage" / f"{path.name}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        summary_path = RESULTS_DIR / f"{path.name}.json"
        if recount and summary_path.exists():
            summary = recount_unsafe(json.loads(summary_path.read_text()), sims)
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
            typer.echo(f"unsafe_writes: {summary['unsafe_writes']} {summary['unsafe_write_tasks']}")


@app.command()
def discover(
    size: Annotated[int, typer.Option(help="Bitext messages to sample")] = 2000,
) -> None:
    """Cluster Bitext support messages (in Korean) into intents: results/discovery.json."""
    from steward.discovery.pipeline import run as run_discovery

    typer.echo(f"Wrote {run_discovery(size)}")


@app.command("export-web")
def export_web() -> None:
    """Copy result summaries (and the discovery report) into web/lib/data for the
    results pages. Per-task scores and run profiles stay out of the bundle."""
    out_dir = RESULTS_DIR.parent / "web" / "lib" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    keep = ("task_success", "profile", "infra_error_tasks", "unsafe_write_tasks")
    runs = []
    for path in sorted(RESULTS_DIR.glob("*.json")):
        data = json.loads(path.read_text())
        if path.name == "discovery.json":
            (out_dir / "discovery.json").write_text(json.dumps(data, ensure_ascii=False))
            continue
        row = {k: v for k, v in data.items() if k not in keep}
        runs.append({"run": path.stem, "client": data.get("client", "retail"), **row})
    (out_dir / "results.json").write_text(json.dumps(runs, ensure_ascii=False, indent=1) + "\n")
    typer.echo(f"Wrote {len(runs)} runs to {out_dir}")


@app.command()
def report() -> None:
    """Print every saved summary as a Markdown table."""
    rows = [
        json.loads(p.read_text())
        for p in sorted(RESULTS_DIR.glob("*.json"))
        if p.name != "discovery.json"
    ]
    if not rows:
        typer.echo("No results yet. Run `steward-eval run` first.")
        raise typer.Exit()
    typer.echo(format_table(rows))


def format_table(rows: list[dict]) -> str:
    header = (
        "| Client | Agent | Lang | Split | Tasks × trials | pass^1 | pass^4 | "
        "Agent $/task | Sim $/task | Sec/task | Unsafe writes | Infra errors |"
    )
    lines = [header, "|" + "---|" * 12]
    for r in rows:
        p4 = r.get("pass^4")
        lines.append(
            f"| {r.get('client', 'retail')} | {r['agent']} | {r['language']} | {r['split']} | "
            f"{r['tasks']} × {r['trials_per_task']} | {r['pass^1']:.3f} | "
            f"{'' if p4 is None else f'{p4:.3f}'} | {r['avg_agent_cost_usd']:.4f} | "
            f"{r['avg_user_sim_cost_usd']:.4f} | {r['avg_duration_s']:.0f} | "
            f"{r.get('unsafe_writes', '')} | {r['infra_errors']} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    app()
