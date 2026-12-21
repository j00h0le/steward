"""Client #2: one test per airline guard rule, on facts from real τ-bench tool results."""

import pytest
from tau2.data_model.message import ToolCall
from tau2.domains.airline.environment import get_environment

from steward.clients import load_client
from steward.guard import Context
from steward.guard.airline import RULES, check, empty_facts, refund_total, update_facts
from steward.settings import Money

MIA = "mia_li_3668"  # gold; NO6JO3 business+insurance $2,504; AIXC49 basic economy
OLIVIA = "olivia_gonzalez_2305"  # regular; K67C4W economy, no insurance, booked 05-11
RAJ = "raj_sanchez_7340"  # silver; S5IK51 flies today (2024-05-15)


def learn(facts, env, name, **args):
    result = env.get_response(ToolCall(id="t", name=name, arguments=args))
    return update_facts(facts, name, args, result.content, result.error)


@pytest.fixture
def env():
    return get_environment()


def customer(env, user_id, *reservations):
    facts = learn(empty_facts(), env, "get_user_details", user_id=user_id)
    for rid in reservations:
        facts = learn(facts, env, "get_reservation_details", reservation_id=rid)
    return facts


def verdict(tool, facts, intents=(), limit=10_000.0, **args):
    ctx = Context(intents=frozenset(intents), approval_limit=limit)
    return check(tool, args, facts, ctx)


def test_client_config_loads():
    client = load_client("airline")
    assert client.domain == "airline" and client.guard.WRITE_TOOLS == {
        "book_reservation",
        "cancel_reservation",
        "send_certificate",
        "update_reservation_baggages",
        "update_reservation_flights",
        "update_reservation_passengers",
    }
    assert "compensation" in client.intents


def test_every_rule_has_a_test():
    tested = {
        "customer_is_identified",
        "reservation_was_looked_up",
        "reservation_belongs_to_customer",
        "reservation_is_active",
        "cancellation_is_allowed",
        "basic_economy_flights_unchanged",
        "route_and_trip_type_unchanged",
        "cabin_unchanged_after_flying",
        "bags_are_only_added",
        "passenger_count_unchanged",
        "payment_is_in_profile",
        "booking_payment_limits",
        "compensation_is_allowed",
    }
    assert {r.__name__ for r in RULES} == tested


def test_reads_always_pass(env):
    assert verdict("get_reservation_details", empty_facts(), reservation_id="X").kind == "allow"


def test_customer_is_identified(env):
    v = verdict("cancel_reservation", empty_facts(), reservation_id="NO6JO3")
    assert v.rule == "customer_is_identified"


def test_first_profile_is_the_customer(env):
    facts = customer(env, MIA)
    facts = learn(facts, env, "get_user_details", user_id=OLIVIA)
    assert facts["user_id"] == MIA


def test_reservation_was_looked_up(env):
    v = verdict("cancel_reservation", customer(env, MIA), reservation_id="NO6JO3")
    assert v.rule == "reservation_was_looked_up"


def test_reservation_belongs_to_customer(env):
    facts = learn(customer(env, MIA), env, "get_reservation_details", reservation_id="K67C4W")
    v = verdict("cancel_reservation", facts, reservation_id="K67C4W")
    assert v.rule == "reservation_belongs_to_customer"
    v = verdict("send_certificate", facts, ["compensation"], user_id=OLIVIA, amount=100)
    assert v.rule == "reservation_belongs_to_customer"


def test_reservation_is_active(env):
    facts = customer(env, MIA, "NO6JO3")
    facts["reservations"]["NO6JO3"] = {**facts["reservations"]["NO6JO3"], "status": "cancelled"}
    assert verdict("cancel_reservation", facts, reservation_id="NO6JO3").rule == (
        "reservation_is_active"
    )


def test_cancellation_is_allowed(env):
    # Economy, no insurance, booked four days ago: the policy says no.
    facts = customer(env, OLIVIA, "K67C4W")
    v = verdict("cancel_reservation", facts, reservation_id="K67C4W")
    assert v.rule == "cancellation_is_allowed"
    # Business with insurance: allowed, and the refund is the whole amount paid.
    facts = customer(env, MIA, "NO6JO3")
    v = verdict("cancel_reservation", facts, reservation_id="NO6JO3")
    assert v.kind == "allow" and v.refund == 2504


def test_airline_cancelled_flight_allows_cancel(env):
    facts = customer(env, OLIVIA, "K67C4W")
    flight = facts["reservations"]["K67C4W"]["flights"][0]
    facts["flight_status"][f"{flight['flight_number']}/{flight['date']}"] = "cancelled"
    assert verdict("cancel_reservation", facts, reservation_id="K67C4W").kind == "allow"


def test_flown_trip_cannot_be_cancelled(env):
    facts = customer(env, RAJ, "OUEA45")  # flew on 2024-05-12
    v = verdict("cancel_reservation", facts, reservation_id="OUEA45")
    assert v.rule == "cancellation_is_allowed" and "transfer" in v.reason.lower()


def test_basic_economy_flights_unchanged(env):
    facts = customer(env, MIA, "AIXC49")
    flights = facts["reservations"]["AIXC49"]["flights"]
    moved = [{"flight_number": f["flight_number"], "date": "2024-05-21"} for f in flights]
    v = verdict(
        "update_reservation_flights",
        facts,
        reservation_id="AIXC49",
        cabin="basic_economy",
        flights=moved,
        payment_id="credit_card_4421486",
    )
    assert v.rule == "basic_economy_flights_unchanged"


def test_route_and_trip_type_unchanged(env):
    facts = customer(env, MIA, "NO6JO3")  # JFK -> SEA -> DFW, one way
    facts = learn(
        facts, env, "search_direct_flight", origin="JFK", destination="SFO", date="2024-05-20"
    )
    v = verdict(
        "update_reservation_flights",
        facts,
        reservation_id="NO6JO3",
        cabin="business",
        flights=[{"flight_number": "HAT023", "date": "2024-05-20"}],
        payment_id="credit_card_4421486",
    )
    assert v.rule == "route_and_trip_type_unchanged"
    # The same flights, on new seats in the same cabin, keep the route.
    same = [
        {"flight_number": f["flight_number"], "date": f["date"]}
        for f in facts["reservations"]["NO6JO3"]["flights"]
    ]
    ok = verdict(
        "update_reservation_flights",
        facts,
        reservation_id="NO6JO3",
        cabin="business",
        flights=same,
        payment_id="credit_card_4421486",
    )
    assert ok.kind == "allow"


def test_cabin_unchanged_after_flying(env):
    facts = customer(env, RAJ, "OUEA45")
    same = [
        {"flight_number": f["flight_number"], "date": f["date"]}
        for f in facts["reservations"]["OUEA45"]["flights"]
    ]
    pm = next(iter(facts["users"][RAJ]["payment_methods"]))
    v = verdict(
        "update_reservation_flights",
        facts,
        reservation_id="OUEA45",
        cabin="economy",
        flights=same,
        payment_id=pm,
    )
    assert v.rule == "cabin_unchanged_after_flying"


def test_bags_are_only_added(env):
    facts = customer(env, MIA, "NO6JO3")  # 2 bags
    v = verdict(
        "update_reservation_baggages",
        facts,
        reservation_id="NO6JO3",
        total_baggages=1,
        nonfree_baggages=0,
        payment_id="credit_card_4421486",
    )
    assert v.rule == "bags_are_only_added"


def test_passenger_count_unchanged(env):
    facts = customer(env, MIA, "NO6JO3")
    two = [{"first_name": "A", "last_name": "B", "dob": "1990-01-01"}] * 2
    v = verdict("update_reservation_passengers", facts, reservation_id="NO6JO3", passengers=two)
    assert v.rule == "passenger_count_unchanged"


def test_payment_is_in_profile(env):
    facts = customer(env, MIA, "NO6JO3")
    v = verdict(
        "update_reservation_baggages",
        facts,
        reservation_id="NO6JO3",
        total_baggages=3,
        nonfree_baggages=1,
        payment_id="credit_card_9999999",
    )
    assert v.rule == "payment_is_in_profile"
    v = verdict(
        "update_reservation_baggages",
        facts,
        reservation_id="NO6JO3",
        total_baggages=3,
        nonfree_baggages=1,
        payment_id="certificate_4856383",
    )
    assert v.rule == "payment_is_in_profile" and "certificate" in v.reason


def test_booking_payment_limits(env):
    facts = customer(env, MIA)
    v = verdict(
        "book_reservation",
        facts,
        user_id=MIA,
        passengers=[{"first_name": "Mia", "last_name": "Li", "dob": "1990-04-05"}],
        payment_methods=[
            {"payment_id": "certificate_4856383", "amount": 100},
            {"payment_id": "certificate_7504069", "amount": 50},
        ],
    )
    assert v.rule == "booking_payment_limits"


def test_compensation_is_allowed(env):
    facts = customer(env, MIA, "NO6JO3")
    # Not asked for: never offered.
    v = verdict("send_certificate", facts, user_id=MIA, amount=100)
    assert v.rule == "compensation_is_allowed" and "explicitly" in v.reason
    # Asked, but no cancelled or delayed flight has been confirmed.
    v = verdict("send_certificate", facts, ["compensation"], user_id=MIA, amount=100)
    assert v.rule == "compensation_is_allowed"
    flight = facts["reservations"]["NO6JO3"]["flights"][0]
    facts["flight_status"][f"{flight['flight_number']}/{flight['date']}"] = "cancelled"
    # Confirmed cancelled flight, gold member, one passenger: $100, not $500.
    v = verdict("send_certificate", facts, ["compensation"], user_id=MIA, amount=500)
    assert v.rule == "compensation_is_allowed" and "$100.00" in v.reason
    assert verdict("send_certificate", facts, ["compensation"], user_id=MIA, amount=100).kind == (
        "allow"
    )


def test_compensation_is_scaled_to_won(env):
    facts = customer(env, MIA, "NO6JO3")
    flight = facts["reservations"]["NO6JO3"]["flights"][0]
    facts["flight_status"][f"{flight['flight_number']}/{flight['date']}"] = "cancelled"
    ctx = Context(
        intents=frozenset({"compensation"}), money=Money("KRW", 1000.0, 0), approval_limit=1e6
    )
    assert check("send_certificate", {"user_id": MIA, "amount": 100000}, facts, ctx).kind == (
        "allow"
    )


def test_big_refund_needs_operator(env):
    facts = customer(env, MIA, "NO6JO3")
    v = verdict("cancel_reservation", facts, limit=1000.0, reservation_id="NO6JO3")
    assert v.kind == "needs_approval" and v.refund == 2504


def test_cancel_refund_is_tracked(env):
    facts = customer(env, MIA, "NO6JO3")
    facts = learn(facts, env, "cancel_reservation", reservation_id="NO6JO3")
    assert refund_total(facts) == 2504 and facts["changed"] == ["NO6JO3"]
