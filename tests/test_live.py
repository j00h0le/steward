"""Paid end-to-end checks. Run with: uv run pytest -m live_api (needs ANTHROPIC_API_KEY)."""

import os

import pytest

from steward.eval.runner import run

pytestmark = [
    pytest.mark.live_api,
    pytest.mark.skipif(not os.getenv("ANTHROPIC_API_KEY"), reason="ANTHROPIC_API_KEY not set"),
]


def test_one_retail_task_through_the_langgraph_wrapper():
    summary = run("langgraph", task_ids=["0"], max_concurrency=1, run_name="live-smoke")
    assert summary["simulations"] == 1
    assert summary["infra_errors"] == 0
