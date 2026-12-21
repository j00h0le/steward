"""Demo accounts for the airline (client #2)."""

from __future__ import annotations


def demo_accounts(env, user_ids: tuple[str, ...] = (), limit: int = 8) -> list[dict]:
    db = env.tools.db
    out = []
    for user_id in user_ids[:limit]:
        user = db.users[user_id]
        records = []
        for rid in user.reservations:
            r = db.reservations[rid]
            route = " → ".join([r.flights[0].origin, *(f.destination for f in r.flights)])
            records.append(
                {
                    "id": rid,
                    "status": r.status or r.cabin.replace("_", " "),
                    "total": float(sum(p.amount for p in r.payment_history)),
                    "items": [f"{route}, {r.flights[0].date}", f"insurance: {r.insurance}"],
                }
            )
        out.append(
            {
                "user_id": user_id,
                "name": f"{user.name.first_name} {user.name.last_name}",
                "email": user.email,
                "zip": user.address.zip,
                "login": f"my user id is {user_id}",
                "membership": user.membership,
                "records": records,
                "has_large_order": any(r["total"] > 1000 for r in records),
            }
        )
    return out
