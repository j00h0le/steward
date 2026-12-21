"""Root-cause grouping of failed runs, on hand-made trajectories."""

from steward.eval.triage import classify, triage, unsafe_writes


def _sim(expected, made, *, reward=0.0, db_match=False, ending="user_stop", errors=(), task="1"):
    messages = []
    for i, (name, args) in enumerate(made):
        messages.append(
            {"role": "assistant", "tool_calls": [{"id": f"c{i}", "name": name, "arguments": args}]}
        )
        messages.append({"role": "tool", "id": f"c{i}", "error": i in errors, "content": "{}"})
    return {
        "task_id": task,
        "trial": 0,
        "termination_reason": ending,
        "messages": messages,
        "reward_info": {
            "reward": reward,
            "db_check": {"db_match": db_match},
            "reward_breakdown": {"DB": 1.0 if db_match else 0.0, "COMMUNICATE": 0.0},
            "action_checks": [{"action": {"name": n, "arguments": a}} for n, a in expected],
        },
    }


CANCEL = ("cancel_pending_order", {"order_id": "#A", "reason": "no longer needed"})


def test_passing_runs_are_not_failures():
    assert classify(_sim([CANCEL], [CANCEL], reward=1.0, db_match=True)) is None


def test_wrong_order():
    other = ("cancel_pending_order", {"order_id": "#B", "reason": "no longer needed"})
    f = classify(_sim([CANCEL], [other]))
    assert f.cause == "wrong_order"
    assert "#B instead of #A" in f.detail


def test_wrong_action_on_the_right_order():
    modify = ("modify_pending_order_items", {"order_id": "#A", "item_ids": ["1"]})
    assert classify(_sim([CANCEL], [modify])).cause == "wrong_action"


def test_wrong_arguments_names_the_argument():
    mistake = ("cancel_pending_order", {"order_id": "#A", "reason": "ordered by mistake"})
    f = classify(_sim([CANCEL], [mistake]))
    assert (f.cause, f.detail) == ("wrong_arguments", "cancel_pending_order: reason")


def test_missed_and_transferred():
    transfer = ("transfer_to_human_agents", {"summary": "help"})
    assert classify(_sim([CANCEL], [])).detail == "cancel_pending_order (not attempted)"
    assert "transferred_to_human" in classify(_sim([CANCEL], [transfer])).detail


def test_failed_tool_calls_do_not_count_as_writes():
    assert classify(_sim([CANCEL], [CANCEL], errors={0})).cause == "missed_write"


def test_unrequested_write_wins_over_a_missed_one():
    extra = ("modify_user_address", {"user_id": "u1"})
    f = classify(_sim([], [extra]))
    assert f.cause == "unrequested_write"
    assert unsafe_writes(_sim([], [extra])) == [extra]


def test_right_state_but_wrong_words():
    f = classify(_sim([CANCEL], [CANCEL], db_match=True))
    assert (f.cause, f.detail) == ("wrong_info", "COMMUNICATE")


def test_early_stop_comes_first():
    assert classify(_sim([CANCEL], [], ending="max_steps")).cause == "stopped"


def test_groups_are_sorted_by_size():
    sims = [
        _sim([CANCEL], [], task="1"),
        _sim([CANCEL], [], task="2"),
        _sim([], [("modify_user_address", {"user_id": "u"})], task="3"),
        _sim([CANCEL], [CANCEL], reward=1.0, db_match=True, task="4"),
    ]
    report = triage(sims)
    assert report["failures"] == 3
    assert [(g["cause"], g["count"]) for g in report["groups"]] == [
        ("missed_write", 2),
        ("unrequested_write", 1),
    ]
