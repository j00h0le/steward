"""What the agent has learned about the shop in this conversation, read from tool results.

The guard never trusts the model's own claims. It checks a proposed write against
facts that came back from the shop's read tools (and from earlier writes), so the
facts are rebuilt from tool results only. Everything is a plain dict so it can be
saved by any LangGraph checkpointer.
"""

from __future__ import annotations

import json
from typing import Any, TypedDict


class Facts(TypedDict, total=False):
    user_id: str | None  # the authenticated customer, from the first find_user_id_* result
    users: dict[str, dict]  # user_id -> {"payment_methods": {id: {"source", "balance"}}}
    orders: dict[str, dict]  # order_id -> {"user_id", "status", "items", "payments"}
    variants: dict[str, dict]  # item_id -> {"product_id", "price", "available"}
    refunds: list[dict]  # [{"order_id", "tool", "amount"}] refunds caused by writes
    reported_refund_total: float  # refund total the agent last stated to the customer


def empty_facts() -> Facts:
    return {
        "user_id": None,
        "users": {},
        "orders": {},
        "variants": {},
        "refunds": [],
        "reported_refund_total": 0.0,
    }


def _order_record(order: dict) -> dict:
    return {
        "user_id": order.get("user_id"),
        "status": order.get("status"),
        "items": [
            {
                "item_id": i.get("item_id"),
                "product_id": i.get("product_id"),
                "price": float(i.get("price", 0)),
            }
            for i in order.get("items", [])
        ],
        "payments": [
            {
                "type": p.get("transaction_type"),
                "amount": float(p.get("amount", 0)),
                "method": p.get("payment_method_id"),
            }
            for p in order.get("payment_history", [])
        ],
        "exchange_price_difference": order.get("exchange_price_difference"),
    }


def refunded_so_far(order: dict) -> float:
    return round(sum(p["amount"] for p in order["payments"] if p["type"] == "refund"), 2)


def paid_so_far(order: dict) -> float:
    return round(sum(p["amount"] for p in order["payments"] if p["type"] == "payment"), 2)


def refund_of_write(tool: str, args: dict, before: dict | None, after: dict) -> float:
    """Money going back to the customer because of one successful write."""
    if tool == "return_delivered_order_items":
        prices = {i["item_id"]: i["price"] for i in after["items"]}
        return round(sum(prices.get(i, 0.0) for i in args.get("item_ids", [])), 2)
    if tool == "exchange_delivered_order_items":
        diff = after.get("exchange_price_difference") or 0.0
        return round(max(0.0, -float(diff)), 2)
    if tool in ("cancel_pending_order", "modify_pending_order_items") and before is not None:
        return round(refunded_so_far(after) - refunded_so_far(before), 2)
    return 0.0


def _parse(content: Any) -> Any:
    if not isinstance(content, str):
        return None
    try:
        return json.loads(content)
    except (json.JSONDecodeError, ValueError):
        return content.strip()


def update_facts(facts: Facts, tool: str, args: dict, content: Any, error: bool) -> Facts:
    """Fold one tool result into the facts. Errors and unknown shapes change nothing."""
    if error:
        return facts
    data = _parse(content)
    facts = {**empty_facts(), **facts}

    if tool in ("find_user_id_by_email", "find_user_id_by_name_zip"):
        # One customer per conversation: the first successful lookup is the customer.
        # Looking up someone else later ("my sister, zip 10121") must not hand the
        # conversation over to them.
        if isinstance(data, str) and data and not data.lower().startswith("error"):
            facts["user_id"] = facts.get("user_id") or data
        return facts
    if not isinstance(data, dict):
        return facts

    if "payment_methods" in data and "user_id" in data:  # a User
        facts["users"] = {
            **facts["users"],
            data["user_id"]: {
                "payment_methods": {
                    pm_id: {"source": pm.get("source"), "balance": pm.get("balance")}
                    for pm_id, pm in data["payment_methods"].items()
                }
            },
        }
    elif "order_id" in data and "items" in data:  # an Order
        before = facts["orders"].get(data["order_id"])
        after = _order_record(data)
        facts["orders"] = {**facts["orders"], data["order_id"]: after}
        refund = refund_of_write(tool, args, before, after)
        if refund > 0:
            facts["refunds"] = [
                *facts["refunds"],
                {"order_id": data["order_id"], "tool": tool, "amount": refund},
            ]
        # Gift card balances move on refunds and payments; re-read the user to be exact.
    elif "variants" in data and "product_id" in data:  # a Product
        facts["variants"] = {
            **facts["variants"],
            **{
                item_id: {
                    "product_id": data["product_id"],
                    "price": float(v.get("price", 0)),
                    "available": bool(v.get("available")),
                }
                for item_id, v in data["variants"].items()
            },
        }
    elif "item_id" in data and "price" in data:  # a single Variant (get_item_details)
        known = facts["variants"].get(data["item_id"], {})
        facts["variants"] = {
            **facts["variants"],
            data["item_id"]: {
                "product_id": known.get("product_id"),
                "price": float(data["price"]),
                "available": bool(data.get("available")),
            },
        }
    return facts


def refund_total(facts: Facts) -> float:
    return round(sum(r["amount"] for r in facts.get("refunds", [])), 2)
