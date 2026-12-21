"""Optional Langfuse tracing, switched on when LANGFUSE_PUBLIC_KEY is set in .env.

- litellm calls (τ²-bench's baseline agent, user simulator, judges) go through
  litellm's built-in "langfuse_otel" callback.
- LangGraph runs pass Langfuse's LangChain callback handler.
"""

from __future__ import annotations

import os
from functools import cache

import steward.settings  # noqa: F401  (loads .env)


def enabled() -> bool:
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


@cache
def enable_litellm_tracing() -> bool:
    if not enabled():
        return False
    import litellm

    if "langfuse_otel" not in litellm.callbacks:
        litellm.callbacks.append("langfuse_otel")
    return True


def langchain_callbacks() -> list:
    """Callbacks for graph.invoke(config={"callbacks": ...}); empty when tracing is off."""
    if not enabled():
        return []
    from langfuse.langchain import CallbackHandler

    return [CallbackHandler()]
