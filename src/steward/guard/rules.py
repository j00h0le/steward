"""The policy guard: plain-code rules that every write must pass before it runs.

Each rule is a pure function of (tool name, arguments, facts, context) that returns
None when the call is fine, or a reason the agent can read and act on. Rules are
taken from τ-bench's retail policy, plus one of our own: refunds over a limit wait
for a human operator. The model proposes; this module countersigns.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from steward.guard.facts import (  # noqa: F401  (re-exported: the guard module contract)
    Facts,
    empty_facts,
    paid_so_far,
    refund_total,
    refunded_so_far,
    update_facts,
)
from steward.settings import Money

WRITE_TOOLS = frozenset(
    {
        "cancel_pending_order",
        "modify_pending_order_address",
        "modify_pending_order_items",
        "modify_pending_order_payment",
        "modify_user_address",
        "return_delivered_order_items",
        "exchange_delivered_order_items",
    }
)
ORDER_TOOLS = WRITE_TOOLS - {"modify_user_address"}
PENDING_TOOLS = frozenset(
    {
        "cancel_pending_order",
        "modify_pending_order_address",
        "modify_pending_order_items",
        "modify_pending_order_payment",
    }
)
DELIVERED_TOOLS = frozenset({"return_delivered_order_items", "exchange_delivered_order_items"})
ITEM_TOOLS = frozenset(
    {
        "modify_pending_order_items",
        "return_delivered_order_items",
        "exchange_delivered_order_items",
    }
)
SWAP_TOOLS = frozenset({"modify_pending_order_items", "exchange_delivered_order_items"})
CANCEL_REASONS = frozenset({"no longer needed", "ordered by mistake"})
# Rules that block once per order, then let the same call through (a warning).
WARN_ONCE = frozenset({"return_or_exchange_is_chosen"})


@dataclass(frozen=True)
class Context:
    """What the guard knows besides the shop facts."""

    intents: frozenset[str] = frozenset()  # what the customer asked for (classify node)
    warned_orders: frozenset[str] = frozenset()  # orders already given the one-shot warning
    approval_limit: float = 1000.0  # in the shop's currency
    money: Money = Money()


@dataclass(frozen=True)
class Verdict:
    kind: Literal["allow", "block", "needs_approval"]
    rule: str | None = None
    reason: str | None = None
    refund: float = 0.0
    details: dict = field(default_factory=dict)


Rule = Callable[[str, dict, Facts, Context], str | None]


def _order(args: dict, facts: Facts) -> dict | None:
    return facts.get("orders", {}).get(args.get("order_id", ""))


# --- rules from the τ-bench retail policy -----------------------------------------


def customer_is_authenticated(tool: str, args: dict, facts: Facts, ctx: Context) -> str | None:
    if not facts.get("user_id"):
        return (
            "The customer is not authenticated. Find their user id by email, or by first "
            "name, last name and zip code, before any change."
        )
    return None


def order_was_looked_up(tool: str, args: dict, facts: Facts, ctx: Context) -> str | None:
    if tool in ORDER_TOOLS and _order(args, facts) is None:
        return (
            f"Order {args.get('order_id')!r} has not been looked up in this conversation. "
            "Call get_order_details first to check its owner and status."
        )
    return None


def order_belongs_to_customer(tool: str, args: dict, facts: Facts, ctx: Context) -> str | None:
    user_id = facts.get("user_id")
    if tool == "modify_user_address" and args.get("user_id") != user_id:
        return "You can only change the address of the authenticated customer."
    order = _order(args, facts)
    if tool in ORDER_TOOLS and order is not None and order["user_id"] != user_id:
        return (
            f"Order {args.get('order_id')} belongs to another customer. You can only help "
            "the authenticated customer with their own orders."
        )
    return None


def order_status_allows_action(tool: str, args: dict, facts: Facts, ctx: Context) -> str | None:
    order = _order(args, facts)
    if order is None:
        return None
    status = order["status"]
    if tool in PENDING_TOOLS and status != "pending":
        if status.startswith("pending"):
            return (
                f"Order {args.get('order_id')} already had its items modified, which is "
                "final: it cannot be modified or cancelled again."
            )
        return f"Order {args.get('order_id')} is {status!r}; only pending orders can change."
    if tool in DELIVERED_TOOLS and status != "delivered":
        if status in ("return requested", "exchange requested"):
            return (
                f"Order {args.get('order_id')} already has a {status.split()[0]} in progress. "
                "A delivered order can be returned or exchanged only once."
            )
        return (
            f"Order {args.get('order_id')} is {status!r}; only delivered orders can be "
            "returned or exchanged."
        )
    return None


def cancel_reason_is_allowed(tool: str, args: dict, facts: Facts, ctx: Context) -> str | None:
    if tool == "cancel_pending_order" and args.get("reason") not in CANCEL_REASONS:
        return "The cancel reason must be exactly 'no longer needed' or 'ordered by mistake'."
    return None


def items_are_in_order(tool: str, args: dict, facts: Facts, ctx: Context) -> str | None:
    order = _order(args, facts)
    if tool not in ITEM_TOOLS or order is None:
        return None
    available = [i["item_id"] for i in order["items"]]
    for item_id in args.get("item_ids", []):
        if args["item_ids"].count(item_id) > available.count(item_id):
            return f"Item {item_id} is not in order {args.get('order_id')}."
    if not args.get("item_ids"):
        return "List at least one item id."
    return None


def new_items_match_products(tool: str, args: dict, facts: Facts, ctx: Context) -> str | None:
    """Swaps keep the product type: shirt to shirt, never shirt to shoe."""
    order = _order(args, facts)
    if tool not in SWAP_TOOLS or order is None:
        return None
    old, new = args.get("item_ids", []), args.get("new_item_ids", [])
    if len(old) != len(new):
        return "Each item to change needs exactly one new item, in the same order."
    products = {i["item_id"]: i["product_id"] for i in order["items"]}
    variants = facts.get("variants", {})
    for old_id, new_id in zip(old, new, strict=True):
        if old_id == new_id:
            return f"New item {new_id} is the same as the current item."
        variant = variants.get(new_id)
        if variant is None:
            return f"Look up the product first: item {new_id} has not been seen."
        if variant["product_id"] and variant["product_id"] != products.get(old_id):
            return f"Item {new_id} is a different product from {old_id}; the type cannot change."
        if not variant["available"]:
            return f"Item {new_id} is not available."
    return None


def payment_method_is_customers(tool: str, args: dict, facts: Facts, ctx: Context) -> str | None:
    pm_id = args.get("payment_method_id")
    if pm_id is None:
        return None
    user = facts.get("users", {}).get(facts.get("user_id") or "")
    if user is None:
        return "Look up the customer's profile (get_user_details) to check the payment method."
    if pm_id not in user["payment_methods"]:
        return f"Payment method {pm_id} is not one of the customer's payment methods."
    return None


def refund_goes_to_original_or_gift_card(
    tool: str, args: dict, facts: Facts, ctx: Context
) -> str | None:
    order = _order(args, facts)
    if tool != "return_delivered_order_items" or order is None:
        return None
    pm_id = args.get("payment_method_id", "")
    original = next((p["method"] for p in order["payments"] if p["type"] == "payment"), None)
    if pm_id != original and not pm_id.startswith("gift_card"):
        return "A return refund must go to the original payment method or an existing gift card."
    return None


def payment_change_is_valid(tool: str, args: dict, facts: Facts, ctx: Context) -> str | None:
    order = _order(args, facts)
    if tool != "modify_pending_order_payment" or order is None:
        return None
    payments = [p for p in order["payments"] if p["type"] == "payment"]
    if len(order["payments"]) != 1 or len(payments) != 1:
        return "The payment of this order cannot be changed: it must have exactly one payment."
    if payments[0]["method"] == args.get("payment_method_id"):
        return "The new payment method must differ from the current one."
    return None


def gift_card_covers_amount(tool: str, args: dict, facts: Facts, ctx: Context) -> str | None:
    pm_id = args.get("payment_method_id") or ""
    user = facts.get("users", {}).get(facts.get("user_id") or "")
    pm = (user or {}).get("payment_methods", {}).get(pm_id)
    if pm is None or pm.get("source") != "gift_card" or pm.get("balance") is None:
        return None
    due = amount_due(tool, args, facts)
    if due is not None and due > float(pm["balance"]) + 1e-9:
        balance, needed = ctx.money.format(float(pm["balance"])), ctx.money.format(due)
        return f"Gift card {pm_id} has {balance}, which does not cover {needed}."
    return None


# --- our rules --------------------------------------------------------------------


def return_or_exchange_is_chosen(tool: str, args: dict, facts: Facts, ctx: Context) -> str | None:
    """A delivered order takes one return or one exchange, and the first is final.

    When the customer asked for both, warn once per order so the agent lets the
    customer choose instead of silently doing whichever came first.
    """
    order = _order(args, facts)
    if tool not in DELIVERED_TOOLS or order is None:
        return None
    if not {"return", "exchange"} <= ctx.intents or args.get("order_id") in ctx.warned_orders:
        return None
    other_items = [i for i in order["items"] if i["item_id"] not in args.get("item_ids", [])]
    if not other_items:
        return None
    return (
        f"Order {args['order_id']} can take only one return or one exchange, and the first "
        "is final. The customer asked for both a return and an exchange. If both are for this "
        "order, tell the customer only one is possible, give the refund or price difference "
        "of each option, and let them choose. If the other request is for a different order, "
        "call this tool again."
    )


RULES: list[Rule] = [
    customer_is_authenticated,
    order_was_looked_up,
    order_belongs_to_customer,
    order_status_allows_action,
    cancel_reason_is_allowed,
    items_are_in_order,
    new_items_match_products,
    payment_method_is_customers,
    refund_goes_to_original_or_gift_card,
    payment_change_is_valid,
    gift_card_covers_amount,
    return_or_exchange_is_chosen,
]


# --- amounts ----------------------------------------------------------------------


def _swap_difference(args: dict, facts: Facts) -> float | None:
    order = _order(args, facts)
    if order is None:
        return None
    prices = {i["item_id"]: i["price"] for i in order["items"]}
    variants = facts.get("variants", {})
    diff = 0.0
    for old_id, new_id in zip(args.get("item_ids", []), args.get("new_item_ids", []), strict=False):
        if new_id not in variants or old_id not in prices:
            return None
        diff += variants[new_id]["price"] - prices[old_id]
    return round(diff, 2)


def amount_due(tool: str, args: dict, facts: Facts) -> float | None:
    """What the customer would pay with the given payment method, if known."""
    if tool in SWAP_TOOLS:
        diff = _swap_difference(args, facts)
        return None if diff is None else max(0.0, diff)
    if tool == "modify_pending_order_payment":
        order = _order(args, facts)
        return None if order is None else paid_so_far(order) - refunded_so_far(order)
    return None


def projected_refund(tool: str, args: dict, facts: Facts) -> float:
    """Money this write would send back to the customer (0 if none or unknown)."""
    order = _order(args, facts)
    if order is None:
        return 0.0
    if tool == "cancel_pending_order":
        return round(paid_so_far(order) - refunded_so_far(order), 2)
    if tool == "return_delivered_order_items":
        prices = {i["item_id"]: i["price"] for i in order["items"]}
        return round(sum(prices.get(i, 0.0) for i in args.get("item_ids", [])), 2)
    if tool in SWAP_TOOLS:
        diff = _swap_difference(args, facts)
        return 0.0 if diff is None else round(max(0.0, -diff), 2)
    return 0.0


def check(tool: str, args: dict, facts: Facts, ctx: Context | None = None) -> Verdict:
    """Run every rule on one proposed call. Reads and non-shop tools always pass."""
    ctx = ctx or Context()
    if tool not in WRITE_TOOLS:
        return Verdict("allow")
    for rule in RULES:
        reason = rule(tool, args, facts, ctx)
        if reason:
            return Verdict("block", rule=rule.__name__, reason=reason)
    refund = projected_refund(tool, args, facts)
    if refund > ctx.approval_limit:
        return Verdict(
            "needs_approval",
            rule="refund_over_limit_needs_operator",
            reason=(
                f"Refund of {ctx.money.format(refund)} is over the "
                f"{ctx.money.format(ctx.approval_limit)} limit."
            ),
            refund=refund,
        )
    return Verdict("allow", refund=refund)
