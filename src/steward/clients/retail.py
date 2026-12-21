"""Demo accounts for the online shop (client #1)."""

from __future__ import annotations


def demo_accounts(env, user_ids: tuple[str, ...] = (), limit: int = 8) -> list[dict]:
    """Test accounts a visitor can play: each has a pending and a delivered order."""
    db = env.tools.db
    picked = []
    for user in sorted(db.users.values(), key=lambda u: u.user_id):
        orders = [db.orders[o] for o in user.orders if o in db.orders]
        if not {"pending", "delivered"} <= {o.status for o in orders}:
            continue
        records = [
            {
                "id": o.order_id,
                "status": o.status,
                "total": round(sum(i.price for i in o.items), 2),
                "items": [i.name for i in o.items],
            }
            for o in orders
        ]
        picked.append(
            {
                "user_id": user.user_id,
                "name": f"{user.name.first_name} {user.name.last_name}",
                "email": user.email,
                "zip": user.address.zip,
                "login": f"my email is {user.email}",
                "records": records,
                "has_large_order": max(r["total"] for r in records) > 1000,
            }
        )
    # Lead with accounts that can trigger an operator approval.
    picked.sort(key=lambda c: not c["has_large_order"])
    return picked[:limit]
