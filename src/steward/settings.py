"""Model choices and run defaults, loaded from the environment (.env)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()

# litellm-style ids (tau2 calls models through litellm). LangChain uses the bare id.
AGENT_MODEL = os.getenv("STEWARD_AGENT_MODEL", "anthropic/claude-sonnet-5-5")
HELPER_MODEL = os.getenv("STEWARD_HELPER_MODEL", "anthropic/claude-haiku-5-5")

# Sonnet 5.5 and Haiku 5.5 reject non-default temperature, so tau2's default
# {"temperature": 0.0} must be replaced. Thinking is turned off for every role:
# tau2 replays history without thinking blocks, and Sonnet 5.5 only accepts
# "between_tools" as its thinking-off mode.
# Prompt caching: the ~7k-token policy + tool schemas and the growing conversation
# are re-sent every turn, so cache reads cut agent input cost by roughly 80%.
# litellm injects the breakpoints; the LangGraph agent uses Anthropic's top-level
# cache_control instead. Same caching for both agents keeps the comparison fair.
CACHE_INJECTION = [
    {"location": "message", "role": "system"},
    {"location": "message", "index": -1},
]
# CI's smoke eval runs Haiku as the agent, which takes "disabled" like the helpers.
AGENT_THINKING = os.getenv("STEWARD_AGENT_THINKING", "between_tools")
AGENT_LLM_ARGS: dict = {
    "thinking": {"type": AGENT_THINKING},
    "max_tokens": 4096,
    "cache_control_injection_points": CACHE_INJECTION,
}
HELPER_LLM_ARGS: dict = {"thinking": {"type": "disabled"}, "max_tokens": 4096}


# Refunds above this many dollars pause for a human operator (guarded agent only).
APPROVAL_LIMIT_USD = float(os.getenv("STEWARD_APPROVAL_LIMIT_USD", "1000"))


@dataclass(frozen=True)
class Money:
    """How a language pack prices the shop. τ-bench's Korean pack keeps the same
    numbers scaled to won: 1 source dollar = 1,000 KRW."""

    code: str = "USD"
    per_dollar: float = 1.0
    decimals: int = 2

    def format(self, amount: float) -> str:
        if self.code == "USD":
            return f"${amount:,.{self.decimals}f}"
        return f"{amount:,.{self.decimals}f} {self.code}"

    def approval_limit(self, usd: float = APPROVAL_LIMIT_USD) -> float:
        return usd * self.per_dollar


MONEY = {"en": Money(), "ko": Money("KRW", 1000.0, 0)}


def money_for(language: str) -> Money:
    return MONEY.get(language, Money())


def bare_model_id(model: str) -> str:
    """'anthropic/claude-sonnet-5-5' -> 'claude-sonnet-5-5' (for langchain-anthropic)."""
    return model.split("/", 1)[1] if model.startswith("anthropic/") else model


@dataclass(frozen=True)
class RunProfile:
    """Everything that must be identical between two agents for a fair comparison."""

    agent_model: str = AGENT_MODEL
    agent_llm_args: dict = field(default_factory=lambda: dict(AGENT_LLM_ARGS))
    user_model: str = HELPER_MODEL
    user_llm_args: dict = field(default_factory=lambda: dict(HELPER_LLM_ARGS))
    judge_model: str = HELPER_MODEL
    judge_llm_args: dict = field(default_factory=lambda: dict(HELPER_LLM_ARGS))
    seed: int = 300
    max_steps: int = 200
