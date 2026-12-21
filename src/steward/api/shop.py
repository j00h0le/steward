"""Each visitor's private copy of the τ-bench shop.

The web API runs on serverless functions, so a conversation's next message may
land on another instance. Instead of keeping a database copy in memory, the graph
state records every successful write, and each tool call rebuilds the visitor's
shop from the pinned database plus those writes. Writes are deterministic, so the
replay gives the same shop every time, and the shared data never changes.
"""

from __future__ import annotations

from functools import cache

from tau2.data_model.message import ToolCall
from tau2.domains.retail.environment import get_environment
from tau2.environment.environment import Environment


def shop_for(writes: list[dict]) -> Environment:
    env = get_environment()  # fresh copy of the pinned retail database
    for i, write in enumerate(writes):
        env.get_response(ToolCall(id=f"replay-{i}", name=write["tool"], arguments=write["args"]))
    return env


def run_tool(name: str, args: dict, writes: list[dict]) -> tuple[str, bool]:
    """Executor for the guarded graph: run one tool on this visitor's shop."""
    result = shop_for(writes).get_response(ToolCall(id="call", name=name, arguments=args))
    return result.content or "", bool(result.error)


@cache
def shop_basics() -> tuple[list, str]:
    env = get_environment()
    return env.get_tools(), env.get_policy()


@cache
def demo_customers(limit: int = 8) -> list[dict]:
    """Test accounts a visitor can play: each has a pending and a delivered order."""
    db = get_environment().tools.db
    picked = []
    for user in sorted(db.users.values(), key=lambda u: u.user_id):
        orders = [db.orders[o] for o in user.orders if o in db.orders]
        statuses = {o.status for o in orders}
        if not {"pending", "delivered"} <= statuses:
            continue
        totals = [sum(i.price for i in o.items) for o in orders]
        picked.append(
            {
                "user_id": user.user_id,
                "name": f"{user.name.first_name} {user.name.last_name}",
                "email": user.email,
                "zip": user.address.zip,
                "orders": [
                    {
                        "order_id": o.order_id,
                        "status": o.status,
                        "total": round(t, 2),
                        "items": [i.name for i in o.items],
                    }
                    for o, t in zip(orders, totals, strict=True)
                ],
                "has_large_order": max(totals) > 1000,
            }
        )
    # Lead with accounts that can trigger an operator approval.
    picked.sort(key=lambda c: not c["has_large_order"])
    return picked[:limit]
