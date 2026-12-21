"""Policy guard for client #2, τ-bench's airline: facts from tool results, and the rules.

Same contract as the retail guard (steward.guard): facts are plain dicts rebuilt
from tool results only, every rule is a pure function of (tool, args, facts,
context) returning None or a reason, and check() returns a Verdict. The airline
policy says outright that "the API does not check" its cancellation and flight
change rules, so these rules are where they get checked.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any

from steward.guard.rules import Context, Rule, Verdict

# τ-bench's airline policy runs on a fixed clock (the Korean pack keeps the same wall time).
NOW = datetime(2024, 5, 15, 15, 0, 0)
TODAY = NOW.date().isoformat()

WRITE_TOOLS = frozenset(
    {
        "book_reservation",
        "cancel_reservation",
        "send_certificate",
        "update_reservation_baggages",
        "update_reservation_flights",
        "update_reservation_passengers",
    }
)
RESERVATION_TOOLS = WRITE_TOOLS - {"book_reservation", "send_certificate"}
FLOWN_STATUSES = frozenset({"flying", "landed"})


def empty_facts() -> dict:
    return {
        "user_id": None,
        "users": {},  # user_id -> {"membership", "payment_methods": {id: source}}
        "reservations": {},  # reservation_id -> record (see _reservation_record)
        "flights": {},  # flight_number -> {"origin", "destination"}
        "flight_status": {},  # "HAT001/2024-05-15" -> status
        "changed": [],  # reservations changed or cancelled in this conversation
        "refunds": [],  # [{"reservation_id", "tool", "amount"}]
        "reported_refund_total": 0.0,
    }


def _reservation_record(r: dict) -> dict:
    return {
        "user_id": r.get("user_id"),
        "origin": r.get("origin"),
        "destination": r.get("destination"),
        "flight_type": r.get("flight_type"),
        "cabin": r.get("cabin"),
        "flights": [
            {k: f.get(k) for k in ("flight_number", "date", "origin", "destination", "price")}
            for f in r.get("flights", [])
        ],
        "passengers": len(r.get("passengers", [])),
        "insurance": r.get("insurance"),
        "created_at": r.get("created_at"),
        "status": r.get("status"),
        "total_baggages": r.get("total_baggages", 0),
        "nonfree_baggages": r.get("nonfree_baggages", 0),
        "paid": round(sum(float(p.get("amount", 0)) for p in r.get("payment_history", [])), 2),
    }


def _parse(content: Any) -> Any:
    if not isinstance(content, str):
        return None
    try:
        return json.loads(content)
    except (json.JSONDecodeError, ValueError):
        return content.strip()


def _learn_flight(facts: dict, flight: dict, date: str | None) -> None:
    number = flight.get("flight_number")
    if not number:
        return
    facts["flights"][number] = {
        "origin": flight.get("origin"),
        "destination": flight.get("destination"),
    }
    if date and flight.get("status"):
        facts["flight_status"][f"{number}/{date}"] = flight["status"]


def update_facts(facts: dict, tool: str, args: dict, content: Any, error: bool) -> dict:
    """Fold one tool result into the facts. Errors and unknown shapes change nothing."""
    if error:
        return facts
    data = _parse(content)
    facts = {**empty_facts(), **facts}
    facts = {k: (dict(v) if isinstance(v, dict) else v) for k, v in facts.items()}

    if tool == "get_flight_status" and isinstance(data, str):
        facts["flight_status"][f"{args.get('flight_number')}/{args.get('date')}"] = data
    elif tool in ("search_direct_flight", "search_onestop_flight") and isinstance(data, list):
        for entry in data:
            for flight in entry if isinstance(entry, list) else [entry]:
                if isinstance(flight, dict):
                    _learn_flight(facts, flight, flight.get("date") or args.get("date"))
    elif isinstance(data, dict) and "membership" in data and "user_id" in data:  # a User
        # One customer per conversation: the first profile looked up is the customer.
        facts["user_id"] = facts.get("user_id") or data["user_id"]
        facts["users"][data["user_id"]] = {
            "membership": data["membership"],
            "payment_methods": {
                pm_id: pm.get("source") for pm_id, pm in data.get("payment_methods", {}).items()
            },
        }
    elif isinstance(data, dict) and "reservation_id" in data:  # a Reservation
        rid = data["reservation_id"]
        before = facts["reservations"].get(rid)
        after = _reservation_record(data)
        facts["reservations"][rid] = after
        for f in after["flights"]:
            facts["flights"].setdefault(
                f["flight_number"], {"origin": f["origin"], "destination": f["destination"]}
            )
        if tool in WRITE_TOOLS:
            facts["changed"] = [*facts["changed"], rid]
            if before is not None and after["paid"] < before["paid"] - 0.005:
                amount = round(before["paid"] - after["paid"], 2)
                facts["refunds"] = [
                    *facts["refunds"],
                    {"reservation_id": rid, "tool": tool, "amount": amount},
                ]
    return facts


def refund_total(facts: dict) -> float:
    return round(sum(r["amount"] for r in facts.get("refunds", [])), 2)


# --- helpers ----------------------------------------------------------------------


def _reservation(args: dict, facts: dict) -> dict | None:
    return facts.get("reservations", {}).get(args.get("reservation_id", ""))


def _customer(facts: dict) -> dict | None:
    return facts.get("users", {}).get(facts.get("user_id") or "")


def _flown(segment: dict, facts: dict) -> bool:
    status = facts.get("flight_status", {}).get(f"{segment['flight_number']}/{segment['date']}")
    return segment["date"] < TODAY or status in FLOWN_STATUSES


def _segments(args: dict) -> list[tuple[str, str]]:
    return [
        (f.get("flight_number", ""), f.get("date", ""))
        for f in args.get("flights", [])
        if isinstance(f, dict)
    ]


def _payment_ids(tool: str, args: dict) -> list[str]:
    if tool == "book_reservation":
        return [p.get("payment_id", "") for p in args.get("payment_methods", [])]
    return [args["payment_id"]] if "payment_id" in args else []


# --- rules from τ-bench's airline policy --------------------------------------------


def customer_is_identified(tool: str, args: dict, facts: dict, ctx: Context) -> str | None:
    if not facts.get("user_id"):
        return (
            "The customer is not identified. Ask for their user id and look up their profile "
            "with get_user_details before any change."
        )
    return None


def reservation_was_looked_up(tool: str, args: dict, facts: dict, ctx: Context) -> str | None:
    if tool in RESERVATION_TOOLS and _reservation(args, facts) is None:
        return (
            f"Reservation {args.get('reservation_id')!r} has not been looked up in this "
            "conversation. Call get_reservation_details first to check its owner and flights."
        )
    return None


def reservation_belongs_to_customer(tool: str, args: dict, facts: dict, ctx: Context) -> str | None:
    user_id = facts.get("user_id")
    if tool in ("book_reservation", "send_certificate") and args.get("user_id") != user_id:
        return "You can only act for the identified customer, on their own user id."
    reservation = _reservation(args, facts)
    if tool in RESERVATION_TOOLS and reservation and reservation["user_id"] != user_id:
        return (
            f"Reservation {args.get('reservation_id')} belongs to another user. You can only "
            "help the identified customer with their own reservations."
        )
    return None


def reservation_is_active(tool: str, args: dict, facts: dict, ctx: Context) -> str | None:
    reservation = _reservation(args, facts)
    if tool in RESERVATION_TOOLS and reservation and reservation["status"] == "cancelled":
        return f"Reservation {args.get('reservation_id')} is already cancelled."
    return None


def cancellation_is_allowed(tool: str, args: dict, facts: dict, ctx: Context) -> str | None:
    """Nothing flown, and one of: booked in the last 24 h, airline cancelled a flight,
    business cabin, or travel insurance (the reason must be health or weather)."""
    reservation = _reservation(args, facts)
    if tool != "cancel_reservation" or reservation is None:
        return None
    if any(_flown(s, facts) for s in reservation["flights"]):
        return (
            "Part of this trip has already been flown, so it cannot be cancelled here. "
            "Transfer the customer to a human agent."
        )
    created = datetime.fromisoformat(reservation["created_at"])
    statuses = facts.get("flight_status", {})
    airline_cancelled = any(
        statuses.get(f"{s['flight_number']}/{s['date']}") == "cancelled"
        for s in reservation["flights"]
    )
    if (
        NOW - created <= timedelta(hours=24)
        or airline_cancelled
        or reservation["cabin"] == "business"
        or reservation["insurance"] == "yes"
    ):
        return None
    return (
        "This reservation cannot be cancelled: it was booked more than 24 hours ago, it is "
        "not business class, it has no travel insurance, and no flight in it is known to be "
        "cancelled by the airline (check with get_flight_status if the customer says so)."
    )


def basic_economy_flights_unchanged(tool: str, args: dict, facts: dict, ctx: Context) -> str | None:
    reservation = _reservation(args, facts)
    if tool != "update_reservation_flights" or reservation is None:
        return None
    current = [(f["flight_number"], f["date"]) for f in reservation["flights"]]
    if reservation["cabin"] == "basic_economy" and _segments(args) != current:
        return "Basic economy flights cannot be changed (the cabin can still be upgraded)."
    return None


def route_and_trip_type_unchanged(tool: str, args: dict, facts: dict, ctx: Context) -> str | None:
    reservation = _reservation(args, facts)
    if tool != "update_reservation_flights" or reservation is None:
        return None
    legs = []
    for number, _date in _segments(args):
        flight = facts.get("flights", {}).get(number)
        if flight is None:
            return f"Flight {number} has not been seen; search for it before changing flights."
        legs.append((flight["origin"], flight["destination"]))
    if not legs:
        return "List every flight of the new itinerary."
    start, end = legs[0][0], legs[-1][1]
    stops = {o for o, _ in legs} | {d for _, d in legs}
    if reservation["flight_type"] == "one_way":
        ok = start == reservation["origin"] and end == reservation["destination"]
    else:
        ok = start == end == reservation["origin"] and reservation["destination"] in stops
    if not ok:
        return (
            "A flight change must keep the reservation's origin, destination and trip type "
            f"({reservation['origin']} to {reservation['destination']}, "
            f"{reservation['flight_type'].replace('_', ' ')})."
        )
    return None


def cabin_unchanged_after_flying(tool: str, args: dict, facts: dict, ctx: Context) -> str | None:
    reservation = _reservation(args, facts)
    if tool != "update_reservation_flights" or reservation is None:
        return None
    if args.get("cabin") != reservation["cabin"] and any(
        _flown(s, facts) for s in reservation["flights"]
    ):
        return "The cabin cannot be changed once any flight in the reservation has been flown."
    return None


def bags_are_only_added(tool: str, args: dict, facts: dict, ctx: Context) -> str | None:
    reservation = _reservation(args, facts)
    if tool != "update_reservation_baggages" or reservation is None:
        return None
    if (
        args.get("total_baggages", 0) < reservation["total_baggages"]
        or args.get("nonfree_baggages", 0) < reservation["nonfree_baggages"]
    ):
        return "Checked bags can be added but not removed."
    return None


def passenger_count_unchanged(tool: str, args: dict, facts: dict, ctx: Context) -> str | None:
    reservation = _reservation(args, facts)
    count = len(args.get("passengers", []))
    if (
        tool == "update_reservation_passengers"
        and reservation
        and count != reservation["passengers"]
    ):
        return "The number of passengers cannot change, not even by a human agent."
    if tool == "book_reservation" and not 1 <= count <= 5:
        return "A reservation has one to five passengers."
    return None


def payment_is_in_profile(tool: str, args: dict, facts: dict, ctx: Context) -> str | None:
    ids = _payment_ids(tool, args)
    if not ids:
        return None
    customer = _customer(facts)
    if customer is None:
        return "Look up the customer's profile (get_user_details) to check the payment method."
    for pm_id in ids:
        if pm_id not in customer["payment_methods"]:
            return f"Payment method {pm_id} is not in the customer's profile."
    if tool in ("update_reservation_flights", "update_reservation_baggages"):
        if customer["payment_methods"][ids[0]] == "certificate":
            return "A change must be paid with one gift card or credit card, not a certificate."
    return None


def booking_payment_limits(tool: str, args: dict, facts: dict, ctx: Context) -> str | None:
    customer = _customer(facts)
    if tool != "book_reservation" or customer is None:
        return None
    sources = [customer["payment_methods"].get(i) for i in _payment_ids(tool, args)]
    limits = {"certificate": 1, "credit_card": 1, "gift_card": 3}
    for source, limit in limits.items():
        if sources.count(source) > limit:
            return (
                "A booking can use at most one travel certificate, one credit card and "
                "three gift cards."
            )
    return None


def compensation_is_allowed(tool: str, args: dict, facts: dict, ctx: Context) -> str | None:
    """Certificates only when asked, only for eligible customers, only the set amounts."""
    if tool != "send_certificate":
        return None
    if "compensation" not in ctx.intents:
        return "Do not offer compensation unless the customer explicitly asks for it."
    customer = _customer(facts) or {}
    mine = {
        rid: r
        for rid, r in facts.get("reservations", {}).items()
        if r["user_id"] == facts.get("user_id")
    }
    statuses = facts.get("flight_status", {})
    allowed: set[float] = set()
    for rid, r in mine.items():
        eligible = (
            customer.get("membership") in ("silver", "gold")
            or r["insurance"] == "yes"
            or r["cabin"] == "business"
        )
        if not eligible:
            continue
        seen = {statuses.get(f"{s['flight_number']}/{s['date']}") for s in r["flights"]}
        if "cancelled" in seen:
            allowed.add(100 * r["passengers"] * ctx.money.per_dollar)
        if "delayed" in seen and rid in facts.get("changed", []):
            allowed.add(50 * r["passengers"] * ctx.money.per_dollar)
    if not allowed:
        return (
            "No compensation is due: it needs a confirmed cancelled flight (or a delayed one "
            "after the reservation was changed or cancelled), checked with get_flight_status, "
            "and a silver or gold member, travel insurance, or business class."
        )
    amount = float(args.get("amount", 0))
    if not any(abs(amount - a) < 0.5 for a in allowed):
        options = ", ".join(ctx.money.format(a) for a in sorted(allowed))
        return f"The certificate amount must be {options} (set by the number of passengers)."
    return None


RULES: list[Rule] = [
    customer_is_identified,
    reservation_was_looked_up,
    reservation_belongs_to_customer,
    reservation_is_active,
    cancellation_is_allowed,
    basic_economy_flights_unchanged,
    route_and_trip_type_unchanged,
    cabin_unchanged_after_flying,
    bags_are_only_added,
    passenger_count_unchanged,
    payment_is_in_profile,
    booking_payment_limits,
    compensation_is_allowed,
]


def projected_refund(tool: str, args: dict, facts: dict) -> float:
    """Money this write would hand to the customer: a cancel refund or a certificate."""
    if tool == "send_certificate":
        return float(args.get("amount", 0))
    reservation = _reservation(args, facts)
    if tool == "cancel_reservation" and reservation is not None:
        return reservation["paid"]
    return 0.0


def check(tool: str, args: dict, facts: dict, ctx: Context | None = None) -> Verdict:
    """Run every rule on one proposed call. Reads always pass."""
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
