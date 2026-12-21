"""Clients: one YAML file per business the agent serves, on the same core.

A client file names the τ-bench domain (tools, policy, database), the guard
module that checks every write, the intents the classifier tags, the approval
limit and the demo accounts. The graph, the eval runner, the API and the web app
read everything client-specific from here, so onboarding a client means a new
YAML file, a guard module and a short account summary, and nothing else.

A guard module exports WRITE_TOOLS, empty_facts(), update_facts(), refund_total()
and check(); see steward.guard.rules (retail) and steward.guard.airline.
"""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any

import yaml

CLIENT_DIR = Path(__file__).parent


@dataclass(frozen=True)
class Client:
    name: str
    title: str
    domain: str  # τ-bench domain
    business: str  # "an online shop", for prompts
    guard: ModuleType
    accounts: ModuleType  # demo_accounts(env, user_ids) for the web app
    intents: dict[str, str]  # intent -> what it means, for the classifier
    approval_limit_usd: float
    state_refund_total: bool  # the reply must state the refund total (retail policy)
    demo_customers: tuple[str, ...]

    @property
    def write_tools(self) -> frozenset[str]:
        return self.guard.WRITE_TOOLS

    def environment(self, **kwargs) -> Any:
        """A fresh τ-bench environment (database copy) for this client."""
        module = importlib.import_module(f"tau2.domains.{self.domain}.environment")
        return module.get_environment(**kwargs)

    def tasks_split(self) -> dict[str, list[str]]:
        module = importlib.import_module(f"tau2.domains.{self.domain}.environment")
        return module.get_tasks_split()


def _load(path: Path) -> Client:
    raw = yaml.safe_load(path.read_text())
    return Client(
        name=raw["name"],
        title=raw["title"],
        domain=raw["domain"],
        business=raw["business"],
        guard=importlib.import_module(raw["guard"]),
        accounts=importlib.import_module(raw["accounts"]),
        intents=dict(raw["intents"]),
        # STEWARD_APPROVAL_LIMIT_USD overrides every client's limit (tests, the demo).
        approval_limit_usd=float(
            os.getenv("STEWARD_APPROVAL_LIMIT_USD") or raw.get("approval_limit_usd", 1000)
        ),
        state_refund_total=bool(raw.get("state_refund_total", False)),
        demo_customers=tuple(raw.get("demo_customers", [])),
    )


@cache
def load_client(name: str) -> Client:
    path = CLIENT_DIR / f"{name}.yaml"
    if not path.exists():
        raise ValueError(f"unknown client {name!r}; choose from {client_names()}")
    return _load(path)


def client_names() -> list[str]:
    return sorted(p.stem for p in CLIENT_DIR.glob("*.yaml"))


def __getattr__(name: str):
    if name == "RETAIL":
        return load_client("retail")
    raise AttributeError(name)
