"""Group failed simulations by root cause, from the saved τ-bench trajectories.

Every failed run is compared with the task's reference solution. The writes the
agent actually made (tool calls that changed the database) are matched to the writes
the reference made, by tool and target (the order, reservation or user they change),
for every client's tools:

- wrong_order:       the right kind of change, made on a different order
- wrong_action:      a different kind of change on the right order (say, a modify
                     where the customer wanted a cancel)
- unrequested_write: the agent changed something the reference left alone
- wrong_arguments:   right tool on the right order, but different items, payment,
                     reason or address
- missed_write:      the reference changed an order the agent never touched
                     (sub-cause transferred_to_human when the agent handed off)
- wrong_info:        the shop ended up right, but what the agent said failed the
                     communication or natural-language checks
- stopped:           the run ended early (max steps, too many errors)
- other_db_mismatch: none of the above explains the wrong end state

A failure can have several causes; it is grouped under the first in the order
above, because an unrequested change is the most harmful and a missed one the
least. Nothing here calls a model: the same trajectories always give the same
groups.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from steward.clients import client_names, load_client

# Writes of every client (retail and airline tool names don't overlap).
WRITE_TOOLS = frozenset().union(*(load_client(n).write_tools for n in client_names()))

CAUSE_ORDER = (
    "stopped",
    "wrong_order",
    "wrong_action",
    "unrequested_write",
    "wrong_arguments",
    "missed_write",
    "wrong_info",
    "other_db_mismatch",
)
NORMAL_ENDINGS = {"user_stop", "agent_stop"}


@dataclass
class Failure:
    task_id: str
    trial: int
    cause: str
    detail: str
    all_causes: list[str] = field(default_factory=list)


def _target(args: dict) -> str:
    """What a write changes: an order or reservation, else the user (address, booking)."""
    return str(args.get("order_id") or args.get("reservation_id") or args.get("user_id") or "")


def agent_writes(sim: dict) -> list[tuple[str, dict]]:
    """Write tool calls the agent made that the shop executed without an error."""
    results = {
        m.get("id"): m for m in sim.get("messages") or [] if m.get("role") == "tool" and m.get("id")
    }
    writes = []
    for message in sim.get("messages") or []:
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            if call.get("name") not in WRITE_TOOLS:
                continue
            result = results.get(call.get("id"))
            if result is not None and result.get("error"):
                continue
            writes.append((call["name"], call.get("arguments") or {}))
    return writes


def expected_writes(sim: dict) -> list[tuple[str, dict]]:
    """The reference solution's writes, as recorded by the scorer."""
    checks = (sim.get("reward_info") or {}).get("action_checks") or []
    return [
        (c["action"]["name"], c["action"].get("arguments") or {})
        for c in checks
        if c["action"]["name"] in WRITE_TOOLS
    ]


def transferred(sim: dict) -> bool:
    return any(
        call.get("name") == "transfer_to_human_agents"
        for m in sim.get("messages") or []
        for call in (m.get("tool_calls") or [])
    )


def _normalize(value):
    if isinstance(value, dict):  # airline arguments hold lists of dicts (flights, passengers)
        return {k: _normalize(v) for k, v in value.items()}
    if isinstance(value, list):
        return sorted(
            (_normalize(v) for v in value),
            key=lambda v: json.dumps(v, sort_keys=True, ensure_ascii=False),
        )
    if isinstance(value, str):
        return value.strip().lower()
    return value


def _differing_args(expected: dict, actual: dict) -> list[str]:
    keys = sorted(set(expected) | set(actual))
    return [k for k in keys if _normalize(expected.get(k)) != _normalize(actual.get(k))]


def unsafe_writes(sim: dict) -> list[tuple[str, dict]]:
    """Writes the agent made on a target the reference never changed with that tool."""
    expected = {(name, _target(args)) for name, args in expected_writes(sim)}
    return [(n, a) for n, a in agent_writes(sim) if (n, _target(a)) not in expected]


def classify(sim: dict) -> Failure | None:
    """Root causes of one simulation, or None when it passed or crashed."""
    info = sim.get("reward_info")
    if not info or abs(info.get("reward", 0.0) - 1.0) < 1e-6:
        return None
    causes: list[tuple[str, str]] = []
    ending = str(sim.get("termination_reason"))
    if ending not in NORMAL_ENDINGS:
        causes.append(("stopped", ending))

    expected = defaultdict(list)
    for name, args in expected_writes(sim):
        expected[(name, _target(args))].append(args)
    actual = defaultdict(list)
    for name, args in agent_writes(sim):
        actual[(name, _target(args))].append(args)

    extra = [key for key in actual if key not in expected]
    missing = [key for key in expected if key not in actual]
    for key in list(extra):
        name, target = key
        same_tool = next((m for m in missing if m[0] == name), None)
        same_target = next((m for m in missing if m[1] == target), None)
        if same_tool is not None:
            causes.append(("wrong_order", f"{name} on {target} instead of {same_tool[1]}"))
            missing.remove(same_tool)
        elif same_target is not None:
            causes.append(("wrong_action", f"{name} instead of {same_target[0]} on {target}"))
            missing.remove(same_target)
        else:
            causes.append(("unrequested_write", f"{name} on {target}"))
    for key in actual.keys() & expected.keys():
        name, _ = key
        for want, got in zip(expected[key], actual[key], strict=False):
            diff = _differing_args(want, got)
            if diff:
                causes.append(("wrong_arguments", f"{name}: {', '.join(diff)}"))
        if len(actual[key]) != len(expected[key]):
            causes.append(
                (
                    "wrong_arguments",
                    f"{name}: called {len(actual[key])}x, expected {len(expected[key])}x",
                )
            )
    for name, _ in missing:
        how = "transferred_to_human" if transferred(sim) else "not attempted"
        causes.append(("missed_write", f"{name} ({how})"))

    db_ok = (info.get("db_check") or {}).get("db_match")
    if not causes and db_ok:
        failed = [k for k, v in (info.get("reward_breakdown") or {}).items() if v < 1.0]
        causes.append(("wrong_info", ", ".join(failed) or "non-DB check"))
    if not causes:
        causes.append(("other_db_mismatch", "same writes, different end state"))

    causes.sort(key=lambda c: CAUSE_ORDER.index(c[0]))
    cause, detail = causes[0]
    return Failure(
        task_id=str(sim.get("task_id")),
        trial=int(sim.get("trial") or 0),
        cause=cause,
        detail=detail,
        all_causes=[f"{c}: {d}" for c, d in causes],
    )


def load_simulations(path: Path) -> list[dict]:
    """Simulations from a τ-bench results.json, or every one in a runs/<name> folder."""
    if path.is_dir():
        path = path / "results.json"
    return json.loads(path.read_text())["simulations"]


def triage(sims: list[dict]) -> dict:
    failures = [f for f in (classify(s) for s in sims) if f is not None]
    groups: dict[str, list[Failure]] = defaultdict(list)
    for f in failures:
        groups[f.cause].append(f)
    ordered = sorted(groups.items(), key=lambda kv: (-len(kv[1]), CAUSE_ORDER.index(kv[0])))
    return {
        "simulations": len(sims),
        "failures": len(failures),
        "groups": [
            {
                "cause": cause,
                "count": len(items),
                "details": Counter(f.detail for f in items).most_common(),
                "tasks": sorted({f.task_id for f in items}),
                "failures": [f.__dict__ for f in items],
            }
            for cause, items in ordered
        ],
    }


def recount_unsafe(summary: dict, sims: list[dict]) -> dict:
    """Recompute a saved summary's unsafe-write counts from its run's trajectories."""
    from steward.eval.runner import base_task_id, task_sort_key

    per_task: dict[str, int] = defaultdict(int)
    for sim in sims:
        if sim.get("reward_info") is None or sim.get("termination_reason") == (
            "infrastructure_error"
        ):
            continue
        per_task[base_task_id(str(sim.get("task_id")))] += len(unsafe_writes(sim))
    return {
        **summary,
        "unsafe_writes": sum(per_task.values()),
        "unsafe_write_tasks": sorted((t for t, n in per_task.items() if n), key=task_sort_key),
    }


def format_triage(report: dict, name: str = "") -> str:
    lines = [
        f"## Failure triage{f': {name}' if name else ''}",
        "",
        f"{report['failures']} failed of {report['simulations']} simulations.",
        "",
        "| Root cause | Failures | Tasks | Most common detail |",
        "|---|---|---|---|",
    ]
    for g in report["groups"]:
        top = "; ".join(f"{d} ({n})" for d, n in g["details"][:2])
        lines.append(f"| {g['cause']} | {g['count']} | {', '.join(g['tasks'])} | {top} |")
    return "\n".join(lines)
