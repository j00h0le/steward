"""The LangGraph wrapper speaks τ-bench's message protocol."""

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from tau2.data_model.message import MultiToolMessage, ToolMessage, UserMessage
from tau2.domains.retail.environment import get_environment

from steward.agents.langgraph_agent import LangGraphAgent, _cost_of, to_langchain, to_tau2


class ScriptedModel(GenericFakeChatModel):
    """Fake chat model that replies from a script and accepts bind_tools."""

    def bind_tools(self, tools, **kwargs):
        return self


def _agent(replies: list[AIMessage]):
    env = get_environment()
    model = ScriptedModel(messages=iter(replies))
    agent = LangGraphAgent(tools=env.get_tools(), domain_policy=env.get_policy(), chat_model=model)
    return agent, env


def test_tool_call_round_trip_through_the_real_environment():
    user = next(iter(get_environment().tools.db.users.values()))
    agent, env = _agent(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "toolu_1",
                        "name": "find_user_id_by_email",
                        "args": {"email": user.email},
                        "type": "tool_call",
                    }
                ],
                usage_metadata={"input_tokens": 1000, "output_tokens": 50, "total_tokens": 1050},
            ),
            AIMessage(content=f"Thanks, I found your account {user.user_id}."),
        ]
    )
    state = agent.get_init_state()

    reply, state = agent.generate_next_message(
        UserMessage(role="user", content=f"Hi, my email is {user.email}"), state
    )
    assert reply.content is None
    assert reply.tool_calls[0].name == "find_user_id_by_email"
    assert reply.cost > 0  # priced from usage via litellm's price map

    tool_result = env.get_response(reply.tool_calls[0])
    assert tool_result.content == user.user_id

    reply, state = agent.generate_next_message(tool_result, state)
    assert reply.tool_calls is None
    assert user.user_id in reply.content
    assert len(state.messages) == 4  # human, ai(tool call), tool, ai


def test_multi_tool_message_becomes_one_langchain_message_per_result():
    msg = MultiToolMessage(
        role="tool",
        tool_messages=[
            ToolMessage(id="a", role="tool", content="1", requestor="assistant"),
            ToolMessage(id="b", role="tool", content="2", requestor="assistant", error=True),
        ],
    )
    converted = to_langchain(msg)
    assert [m.tool_call_id for m in converted] == ["a", "b"]
    assert converted[1].status == "error"


def test_text_blocks_are_joined_and_tool_calls_win_over_text():
    ai = AIMessage(
        content=[{"type": "text", "text": "Let me check."}],
        tool_calls=[
            {
                "id": "t",
                "name": "get_order_details",
                "args": {"order_id": "#W1"},
                "type": "tool_call",
            }
        ],
    )
    msg = to_tau2(ai, "anthropic/claude-sonnet-5-5")
    assert msg.content is None and msg.tool_calls[0].arguments == {"order_id": "#W1"}

    msg = to_tau2(AIMessage(content=[{"type": "text", "text": "Done."}]), "x")
    assert msg.content == "Done." and msg.cost == 0.0


def test_cache_reads_are_priced_below_fresh_input():
    fresh = to_tau2(
        AIMessage(
            content="ok",
            usage_metadata={
                "input_tokens": 10_000,
                "output_tokens": 0,
                "total_tokens": 10_000,
            },
        ),
        "anthropic/claude-sonnet-5-5",
    )
    cached = to_tau2(
        AIMessage(
            content="ok",
            usage_metadata={
                "input_tokens": 10_000,
                "output_tokens": 0,
                "total_tokens": 10_000,
                "input_token_details": {"cache_read": 9_000},
            },
        ),
        "anthropic/claude-sonnet-5-5",
    )
    assert 0 < cached.cost < fresh.cost / 2


def test_both_agents_cache_the_prompt():
    from steward.agents.langgraph_agent import bind_model, make_chat_model
    from steward.settings import AGENT_LLM_ARGS

    assert AGENT_LLM_ARGS["cache_control_injection_points"]  # litellm path (baseline)
    bound = bind_model(
        make_chat_model("anthropic/claude-sonnet-5-5"), get_environment().get_tools()
    )
    assert bound.kwargs["cache_control"] == {"type": "ephemeral"}  # LangChain path


def test_cost_includes_cache_writes_reported_per_lifetime():
    usage = {
        "input_tokens": 6699,
        "output_tokens": 40,
        "input_token_details": {
            "cache_read": 0,
            "cache_creation": 0,
            "ephemeral_5m_input_tokens": 6695,
        },
    }
    # 4 fresh tokens at $2/M, 6695 cache writes at $2.50/M, 40 output at $10/M.
    assert _cost_of("anthropic/claude-sonnet-5-5", usage) == pytest.approx(0.0171455)
