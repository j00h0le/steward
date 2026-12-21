"""The guarded graph end to end, with scripted models and the real τ-bench shop."""

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from tau2.data_model.message import UserMessage
from tau2.domains.retail.environment import get_environment

from steward.agents.graph import Confirmation, Intents, last_exchange, states_amount
from steward.agents.langgraph_agent import LangGraphAgent

MEI_EMAIL = "mei.davis6811@example.com"
RETURN_BOTTLE = {
    "order_id": "#W2890441",
    "item_ids": ["2366567022"],
    "payment_method_id": "credit_card_1061405",
}


class ScriptedModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


class ScriptedHelper(GenericFakeChatModel):
    """Answers classify and confirm calls from two scripts."""

    intents: list = []
    confirmations: list = []

    def with_structured_output(self, schema, include_raw=False):
        def answer(_messages):
            if issubclass(schema, Intents):
                parsed = schema(intents=self.intents.pop(0) if self.intents else ["other"])
            else:
                parsed = Confirmation(confirmed=self.confirmations.pop(0), reason="scripted")
            return {"parsed": parsed, "raw": AIMessage(content=""), "parsing_error": None}

        return RunnableLambda(answer)


def call(name, args, id_="toolu_x"):
    return AIMessage(
        content="", tool_calls=[{"id": id_, "name": name, "args": args, "type": "tool_call"}]
    )


def make_agent(replies, *, intents=None, confirmations=None, operator=None, limit=1000.0):
    env = get_environment()
    helper = ScriptedHelper(
        messages=iter([]), intents=intents or [], confirmations=confirmations or []
    )
    kwargs = {"operator": operator} if operator else {}
    agent = LangGraphAgent(
        tools=env.get_tools(),
        domain_policy=env.get_policy(),
        chat_model=ScriptedModel(messages=iter(replies)),
        helper_model=helper,
        guarded=True,
        approval_limit=limit,
        **kwargs,
    )
    return agent, env


def run_tools(agent, env, reply, state):
    """Play τ-bench's part: run each tool call and hand the result back."""
    while reply.tool_calls:
        reply, state = agent.generate_next_message(env.get_response(reply.tool_calls[0]), state)
    return reply, state


def say(agent, state, text):
    return agent.generate_next_message(UserMessage(role="user", content=text), state)


def authenticated_with_order(extra_replies, **kwargs):
    """Agent that logs Mei in, reads her delivered order, then follows extra_replies."""
    replies = [
        call("find_user_id_by_email", {"email": MEI_EMAIL}, "t1"),
        call("get_user_details", {"user_id": "mei_davis_8935"}, "t2"),
        call("get_order_details", {"order_id": "#W2890441"}, "t3"),
        AIMessage(content="I will return the water bottle ($54.04) to your credit card. Yes?"),
        *extra_replies,
    ]
    agent, env = make_agent(replies, **kwargs)
    state = agent.get_init_state()
    reply, state = say(agent, state, f"Return my water bottle. {MEI_EMAIL}")
    reply, state = run_tools(agent, env, reply, state)
    return agent, env, state, reply


def tool_errors(state):
    return [m.content for m in state.messages if getattr(m, "status", None) == "error"]


def test_unauthenticated_write_is_blocked_and_never_reaches_the_shop():
    agent, _ = make_agent(
        [
            call("cancel_pending_order", {"order_id": "#W1267569", "reason": "no longer needed"}),
            AIMessage(content="First I need to verify your identity."),
        ]
    )
    reply, state = say(agent, agent.get_init_state(), "Cancel order #W1267569")
    assert reply.tool_calls is None  # the blocked call was not handed to τ-bench
    assert "verify" in reply.content
    assert "customer_is_authenticated" in tool_errors(state)[0]


def test_confirmed_write_is_handed_to_the_shop():
    agent, env, state, reply = authenticated_with_order(
        [
            call("return_delivered_order_items", RETURN_BOTTLE, "t4"),
            AIMessage(content="Done: $54.04 goes back to your card."),
        ],
        confirmations=[True],
    )
    assert "54.04" in reply.content
    reply, state = say(agent, state, "yes")
    assert reply.tool_calls[0].name == "return_delivered_order_items"
    reply, state = run_tools(agent, env, reply, state)
    assert env.tools.db.orders["#W2890441"].status == "return requested"
    assert reply.cost >= 0


def test_write_without_a_yes_is_sent_back():
    agent, env, state, _ = authenticated_with_order(
        [
            call("return_delivered_order_items", RETURN_BOTTLE, "t4"),
            AIMessage(content="Please confirm with yes."),
        ],
        confirmations=[False],
    )
    reply, state = say(agent, state, "hmm, what about the chair?")
    assert reply.tool_calls is None
    assert tool_errors(state)[-1].startswith("Not confirmed")
    assert env.tools.db.orders["#W2890441"].status == "delivered"


def test_large_refund_waits_for_the_operator():
    seen = []

    def operator(request):
        seen.append(request)
        return {"approved": False, "note": "needs a manager"}

    agent, env, state, _ = authenticated_with_order(
        [
            call("return_delivered_order_items", RETURN_BOTTLE, "t4"),
            AIMessage(content="Sorry, this refund could not be approved."),
        ],
        confirmations=[True],
        operator=operator,
        limit=50.0,
    )
    reply, state = say(agent, state, "yes")
    assert seen and seen[0]["refund"] == 54.04
    assert reply.tool_calls is None
    assert tool_errors(state)[-1].startswith("Denied by an operator")


def test_benchmark_operator_approves_within_policy():
    agent, env, state, _ = authenticated_with_order(
        [call("return_delivered_order_items", RETURN_BOTTLE, "t4")],
        confirmations=[True],
        limit=50.0,
    )
    reply, state = say(agent, state, "yes")
    assert reply.tool_calls[0].name == "return_delivered_order_items"


def test_reply_without_the_refund_total_is_rewritten():
    agent, env, state, _ = authenticated_with_order(
        [
            call("return_delivered_order_items", RETURN_BOTTLE, "t4"),
            AIMessage(content="All done! You'll get an email."),
            AIMessage(content="All done! $54.04 will be refunded to your card."),
        ],
        confirmations=[True],
    )
    reply, state = say(agent, state, "yes")
    reply, state = run_tools(agent, env, reply, state)
    assert "54.04" in reply.content
    assert not any("All done! You'll" in str(m.content) for m in state.messages)


def test_amounts_are_found_in_any_format():
    assert states_amount("총 환불 금액은 8,276.23달러입니다.", 8276.23)
    assert states_amount("a refund of $3131.1", 3131.10)
    assert not states_amount("a refund of $3131", 3131.10)


def test_last_exchange_pairs_the_summary_with_the_reply():
    from langchain_core.messages import HumanMessage

    messages = [
        AIMessage(content="Return the bottle for $54.04?"),
        HumanMessage(content="yes"),
        call("return_delivered_order_items", RETURN_BOTTLE),
    ]
    assert last_exchange(messages) == ("Return the bottle for $54.04?", "yes")
    assert last_exchange([HumanMessage(content="hi"), messages[-1]]) is None


def test_airline_client_runs_on_the_same_graph():
    """Client #2 end to end: the airline guard blocks a cancel its policy forbids."""
    from tau2.domains.airline.environment import get_environment as airline_env

    from steward.clients import load_client

    env = airline_env()
    replies = [
        call("get_user_details", {"user_id": "olivia_gonzalez_2305"}, "a1"),
        call("get_reservation_details", {"reservation_id": "K67C4W"}, "a2"),
        call("cancel_reservation", {"reservation_id": "K67C4W"}, "a3"),
        AIMessage(content="Sorry, this reservation can't be cancelled under our policy."),
    ]
    agent = LangGraphAgent(
        tools=env.get_tools(),
        domain_policy=env.get_policy(),
        chat_model=ScriptedModel(messages=iter(replies)),
        helper_model=ScriptedHelper(messages=iter([]), intents=[["cancel"]], confirmations=[]),
        guarded=True,
        client=load_client("airline"),
    )
    state = agent.get_init_state()
    reply, state = say(agent, state, "Cancel K67C4W please, user id olivia_gonzalez_2305")
    reply, state = run_tools(agent, env, reply, state)
    assert "can't be cancelled" in reply.content
    blocked = [m for m in state.messages if getattr(m, "status", "") == "error"]
    assert blocked and "cancellation_is_allowed" in blocked[0].content
    assert env.tools.db.reservations["K67C4W"].status is None
