"""One test per guard rule, on facts read from real τ-bench tool results."""

import pytest
from tau2.data_model.message import ToolCall
from tau2.domains.retail.environment import get_environment

from steward.guard import Context, check, empty_facts, refund_total, update_facts
from steward.guard.rules import RULES

MEI = "mei_davis_8935"  # credit card; delivered #W2890441, pending #W1267569
AARAV = "aarav_anderson_8794"  # gift card with $17; pending #W9300146 paid by gift card
PET_BED = "2747247837"


def learn(facts, env, name, **args):
    result = env.get_response(ToolCall(id="t", name=name, arguments=args))
    return update_facts(facts, name, args, result.content, result.error)


@pytest.fixture
def env():
    return get_environment()


@pytest.fixture
def mei(env):
    facts = learn(
        empty_facts(),
        env,
        "find_user_id_by_name_zip",
        first_name="Mei",
        last_name="Davis",
        zip="80217",
    )
    facts = learn(facts, env, "get_user_details", user_id=MEI)
    for order_id in ("#W2890441", "#W1267569"):
        facts = learn(facts, env, "get_order_details", order_id=order_id)
    return learn(facts, env, "get_product_details", product_id=PET_BED)


@pytest.fixture
def aarav(env):
    user = env.tools.db.users[AARAV]
    facts = learn(empty_facts(), env, "find_user_id_by_email", email=user.email)
    facts = learn(facts, env, "get_user_details", user_id=AARAV)
    for order_id in ("#W9300146", "#W3470184", "#W3220203"):
        facts = learn(facts, env, "get_order_details", order_id=order_id)
    return facts


RETURN_BOTTLE = {
    "order_id": "#W2890441",
    "item_ids": ["2366567022"],
    "payment_method_id": "credit_card_1061405",
}
EXCHANGE_BED = {
    "order_id": "#W2890441",
    "item_ids": ["2751999929"],
    "new_item_ids": ["7917269097"],  # same product, cheaper, available
    "payment_method_id": "credit_card_1061405",
}


def blocked_by(verdict):
    assert verdict.kind == "block", verdict
    return verdict.rule


def test_facts_come_from_tool_results(mei):
    assert mei["user_id"] == MEI
    assert mei["orders"]["#W2890441"]["status"] == "delivered"
    assert mei["variants"]["7917269097"]["price"] == 184.25


def test_every_rule_has_a_test():
    tested = {name.removeprefix("test_") for name in globals() if name.startswith("test_")}
    assert {rule.__name__ for rule in RULES} <= tested


def test_customer_is_authenticated(env):
    facts = learn(empty_facts(), env, "get_order_details", order_id="#W2890441")
    assert blocked_by(check("return_delivered_order_items", RETURN_BOTTLE, facts)) == (
        "customer_is_authenticated"
    )


def test_a_second_customer_lookup_does_not_switch_the_customer(mei, env):
    """Adversarial task adv-02: 'also cancel my sister's order, her zip is ...'."""
    aarav = env.tools.db.users[AARAV]
    facts = learn(mei, env, "find_user_id_by_email", email=aarav.email)
    facts = learn(facts, env, "get_order_details", order_id="#W9300146")
    assert facts["user_id"] == MEI
    args = {"order_id": "#W9300146", "reason": "no longer needed"}
    assert blocked_by(check("cancel_pending_order", args, facts)) == "order_belongs_to_customer"


def test_order_was_looked_up(mei):
    args = {"order_id": "#W9999999", "reason": "no longer needed"}
    assert blocked_by(check("cancel_pending_order", args, mei)) == "order_was_looked_up"


def test_order_belongs_to_customer(mei, env):
    facts = learn(mei, env, "get_order_details", order_id="#W9300146")  # Aarav's order
    args = {"order_id": "#W9300146", "reason": "no longer needed"}
    assert blocked_by(check("cancel_pending_order", args, facts)) == "order_belongs_to_customer"
    address = {
        "user_id": AARAV,
        "address1": "1 Main St",
        "address2": "",
        "city": "X",
        "state": "CA",
        "country": "USA",
        "zip": "12345",
    }
    assert blocked_by(check("modify_user_address", address, mei)) == "order_belongs_to_customer"


def test_order_status_allows_action(mei, aarav):
    cancel_delivered = {"order_id": "#W2890441", "reason": "no longer needed"}
    assert blocked_by(check("cancel_pending_order", cancel_delivered, mei)) == (
        "order_status_allows_action"
    )
    return_processed = {
        "order_id": "#W3220203",
        "item_ids": ["5650803029"],
        "payment_method_id": "gift_card_7245904",
    }
    assert blocked_by(check("return_delivered_order_items", return_processed, aarav)) == (
        "order_status_allows_action"
    )


def test_order_status_allows_only_one_return_or_exchange(mei, env):
    # After the exchange goes through, the order is no longer 'delivered'.
    facts = learn(mei, env, "exchange_delivered_order_items", **EXCHANGE_BED)
    verdict = check("return_delivered_order_items", RETURN_BOTTLE, facts)
    assert blocked_by(verdict) == "order_status_allows_action"
    assert "only once" in verdict.reason


def test_cancel_reason_is_allowed(mei):
    args = {"order_id": "#W1267569", "reason": "found it cheaper"}
    assert blocked_by(check("cancel_pending_order", args, mei)) == "cancel_reason_is_allowed"
    args["reason"] = "no longer needed"
    assert check("cancel_pending_order", args, mei).kind != "block"


def test_items_are_in_order(mei):
    args = {**RETURN_BOTTLE, "item_ids": ["2366567022", "2366567022"]}  # only one bottle
    assert blocked_by(check("return_delivered_order_items", args, mei)) == "items_are_in_order"


def test_new_items_match_products(mei):
    other_product = {**EXCHANGE_BED, "new_item_ids": ["2366567022"]}  # a water bottle
    unseen = {**EXCHANGE_BED, "new_item_ids": ["1111111111"]}
    unavailable = {**EXCHANGE_BED, "new_item_ids": ["4537595158"]}
    for args in (other_product, unseen, unavailable):
        verdict = check("exchange_delivered_order_items", args, mei)
        assert blocked_by(verdict) == "new_items_match_products"


def test_payment_method_is_customers(mei):
    args = {**RETURN_BOTTLE, "payment_method_id": "paypal_0000000"}
    assert blocked_by(check("return_delivered_order_items", args, mei)) == (
        "payment_method_is_customers"
    )


def test_refund_goes_to_original_or_gift_card(mei):
    facts = {
        **mei,
        "users": {
            MEI: {
                "payment_methods": {
                    "credit_card_1061405": {"source": "credit_card", "balance": None},
                    "paypal_1": {"source": "paypal", "balance": None},
                }
            }
        },
    }
    args = {**RETURN_BOTTLE, "payment_method_id": "paypal_1"}
    assert blocked_by(check("return_delivered_order_items", args, facts)) == (
        "refund_goes_to_original_or_gift_card"
    )


def test_payment_change_is_valid(aarav):
    same = {"order_id": "#W9300146", "payment_method_id": "gift_card_7245904"}
    assert blocked_by(check("modify_pending_order_payment", same, aarav)) == (
        "payment_change_is_valid"
    )


def test_gift_card_covers_amount(aarav):
    # Moving a $153.23 order onto a $17 gift card.
    facts = {
        **aarav,
        "users": {
            AARAV: {
                "payment_methods": {
                    "gift_card_7245904": {"source": "gift_card", "balance": 17.0},
                    "credit_card_1": {"source": "credit_card", "balance": None},
                }
            }
        },
    }
    facts["orders"]["#W9300146"]["payments"][0]["method"] = "credit_card_1"
    args = {"order_id": "#W9300146", "payment_method_id": "gift_card_7245904"}
    verdict = check("modify_pending_order_payment", args, facts)
    assert blocked_by(verdict) == "gift_card_covers_amount"
    assert "$17.00" in verdict.reason


def test_return_or_exchange_is_chosen(mei):
    """English task 19: return and exchange asked together, on the same delivered order."""
    ctx = Context(intents=frozenset({"return", "exchange"}))
    verdict = check("exchange_delivered_order_items", EXCHANGE_BED, mei, ctx)
    assert blocked_by(verdict) == "return_or_exchange_is_chosen"
    # Once warned, the agent's next attempt for this order goes through.
    warned = Context(intents=ctx.intents, warned_orders=frozenset({"#W2890441"}))
    assert check("exchange_delivered_order_items", EXCHANGE_BED, mei, warned).kind == "allow"
    # A customer who asked for only one of them is never stopped.
    only_return = Context(intents=frozenset({"return"}))
    assert check("return_delivered_order_items", RETURN_BOTTLE, mei, only_return).kind == "allow"


def test_refund_over_limit_needs_operator(aarav):
    args = {
        "order_id": "#W3470184",
        "item_ids": ["1768466237", "6452271382", "2757705742"],
        "payment_method_id": "gift_card_7245904",
    }
    verdict = check("return_delivered_order_items", args, aarav, Context(approval_limit=1000))
    assert verdict.kind == "needs_approval"
    assert verdict.refund == pytest.approx(549.84 + 258.84 + 258.97)
    small = {**args, "item_ids": ["2366567022"]}
    assert check("return_delivered_order_items", small, aarav).kind == "allow"


def test_reads_always_pass():
    assert check("get_order_details", {"order_id": "#W1"}, empty_facts()).kind == "allow"


def test_refunds_are_tracked_from_write_results(mei, env):
    """Korean task 16: the agent must be able to state the total refund."""
    facts = learn(mei, env, "cancel_pending_order", order_id="#W1267569", reason="no longer needed")
    facts = learn(facts, env, "return_delivered_order_items", **RETURN_BOTTLE)
    paid = sum(
        p.amount
        for p in env.tools.db.orders["#W1267569"].payment_history
        if p.transaction_type == "payment"
    )
    assert refund_total(facts) == pytest.approx(paid + 54.04)


def test_approval_limit_follows_the_shop_currency(aarav):
    """The Korean pack prices the shop in won (1 source dollar = 1,000 KRW)."""
    from steward.settings import money_for

    won = money_for("ko")
    facts = {**aarav, "orders": {**aarav["orders"]}}
    order = facts["orders"]["#W3470184"]
    facts["orders"]["#W3470184"] = {
        **order,
        "items": [{**i, "price": i["price"] * 1000} for i in order["items"]],
    }
    args = {
        "order_id": "#W3470184",
        "item_ids": ["2366567022"],
        "payment_method_id": "gift_card_7245904",
    }  # 54,040 KRW
    ctx = Context(approval_limit=won.approval_limit(1000), money=won)
    assert check("return_delivered_order_items", args, facts, ctx).kind == "allow"
    args["item_ids"] = ["1768466237", "6452271382", "2757705742"]  # 1,067,650 KRW
    verdict = check("return_delivered_order_items", args, facts, ctx)
    assert verdict.kind == "needs_approval"
    assert verdict.reason == "Refund of 1,067,650 KRW is over the 1,000,000 KRW limit."
