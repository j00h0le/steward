"""Task selection, config building and pass^k, without calling any model."""

from types import SimpleNamespace

import pytest

from steward.eval.cli import format_table
from steward.eval.runner import (
    build_config,
    configure_tau2,
    message_cost,
    pass_hat_k,
    select_task_ids,
    strip_code_fence,
    summarize,
)
from steward.settings import RunProfile


@pytest.fixture(scope="module", autouse=True)
def _configured():
    configure_tau2(RunProfile())


def test_pass_hat_k_matches_tau_bench_definition():
    assert pass_hat_k(4, 4, 4) == 1.0
    assert pass_hat_k(4, 3, 4) == 0.0
    assert pass_hat_k(4, 2, 1) == 0.5
    assert pass_hat_k(4, 3, 2) == pytest.approx(0.5)  # C(3,2)/C(4,2)


@pytest.mark.parametrize(
    ("language", "split", "expected"),
    [("en", "train", 74), ("en", "test", 40), ("ko", "train", 28), ("ko", "test", 22)],
)
def test_unpaired_split_sizes(language, split, expected):
    assert len(select_task_ids(language, split, paired=False)) == expected


def test_paired_dev_set_is_the_same_tasks_in_both_languages():
    en = select_task_ids("en", "train", num_tasks=20)
    ko = select_task_ids("ko", "train", num_tasks=20)
    assert en == [t.split("_")[0] for t in ko]
    assert en[:3] == ["6", "8", "11"]


def test_korean_tasks_follow_the_english_split():
    train = select_task_ids("ko", "train", num_tasks=5)
    assert all(t.endswith("_ko_identity") for t in train)
    assert {t.split("_")[0] for t in train} <= set(select_task_ids("en", "train"))
    assert not {t.split("_")[0] for t in train} & set(select_task_ids("en", "test"))


def test_both_agents_get_the_same_models_and_judges():
    profile = RunProfile()
    a = build_config("baseline", profile, task_ids=["0"], run_name="t")
    b = build_config("langgraph", profile, task_ids=["0"], run_name="t")
    for field in ("llm_agent", "llm_args_agent", "llm_user", "llm_args_user", "seed"):
        assert getattr(a, field) == getattr(b, field)
    assert a.communicate_scoring.judge.model == profile.judge_model
    assert "temperature" not in a.llm_args_agent  # Sonnet 5.5 rejects it


def test_nl_assertion_judge_is_redirected():
    from tau2.evaluator import evaluator_nl_assertions as nl

    assert nl.DEFAULT_LLM_NL_ASSERTIONS == RunProfile().judge_model


def _sim(task_id, reward, trial, termination="user_stop"):
    return SimpleNamespace(
        task_id=task_id,
        trial=trial,
        reward_info=SimpleNamespace(reward=reward),
        termination_reason=SimpleNamespace(value=termination),
        agent_cost=0.02,
        user_cost=0.001,
        duration=30.0,
    )


def test_summary_and_table():
    sims = [_sim("1", 1.0, t) for t in range(4)] + [
        _sim("2", r, t) for t, r in enumerate([1.0, 0.0, 1.0, 1.0])
    ]
    summary = summarize(
        SimpleNamespace(simulations=sims),
        agent="baseline",
        language="en",
        split="train",
        profile=RunProfile(),
    )
    assert summary["pass^1"] == pytest.approx((1 + 0.75) / 2)
    assert summary["pass^4"] == pytest.approx(0.5)
    assert summary["avg_agent_cost_usd"] == pytest.approx(0.02)
    assert "| baseline | en | train | 2 × 4 | 0.875 | 0.500 |" in format_table([summary])


def test_infra_errors_are_excluded_from_scores_and_listed():
    sims = [_sim("1", 1.0, 0), _sim("2", 0.0, 0, termination="infrastructure_error")]
    summary = summarize(
        SimpleNamespace(simulations=sims),
        agent="baseline",
        language="en",
        split="train",
        profile=RunProfile(),
    )
    assert summary["pass^1"] == 1.0
    assert summary["tasks"] == 1
    assert summary["infra_error_tasks"] == ["2"]


def test_agent_cost_ignores_uncosted_greeting():
    from tau2.data_model.message import AssistantMessage, UserMessage

    sim = SimpleNamespace(
        agent_cost=None,
        user_cost=None,
        messages=[
            AssistantMessage(role="assistant", content="Hi! How can I help you today?"),
            UserMessage(role="user", content="cancel my order", cost=0.001),
            AssistantMessage(role="assistant", content="Sure.", cost=0.05),
            AssistantMessage(role="assistant", content="Done.", cost=0.04),
        ],
    )
    assert message_cost(sim, "assistant") == pytest.approx(0.09)
    assert message_cost(sim, "user") == pytest.approx(0.001)


@pytest.mark.parametrize(
    "raw",
    [
        '{"results": []}',
        '```json\n{"results": []}\n```',
        '```\n{"results": []}\n```\n',
    ],
)
def test_judge_reply_fences_are_stripped(raw):
    import json

    assert json.loads(strip_code_fence(raw)) == {"results": []}


def test_nl_judge_generate_is_wrapped_once():
    from tau2.evaluator import evaluator_nl_assertions as nl

    configure_tau2(RunProfile())
    assert nl.generate._strips_fences
    assert not getattr(nl.generate.__closure__[0].cell_contents, "_strips_fences", False)
