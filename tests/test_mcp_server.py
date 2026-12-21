"""The MCP server exposes the 16 retail tools over a private copy of the shop DB."""

from fastmcp import Client

from steward.mcp.retail_server import build_server

READ_TOOLS = {
    "find_user_id_by_email",
    "find_user_id_by_name_zip",
    "get_order_details",
    "get_product_details",
    "get_item_details",
    "get_user_details",
    "list_all_product_types",
}
WRITE_TOOLS = {
    "cancel_pending_order",
    "exchange_delivered_order_items",
    "modify_pending_order_address",
    "modify_pending_order_items",
    "modify_pending_order_payment",
    "modify_user_address",
    "return_delivered_order_items",
}


def _pending_order_id(env) -> str:
    return next(oid for oid, o in env.tools.db.orders.items() if o.status == "pending")


async def test_lists_all_sixteen_tools_with_hints():
    server, _ = build_server()
    async with Client(server) as client:
        tools = {t.name: t for t in await client.list_tools()}
    assert len(tools) == 16
    assert READ_TOOLS | WRITE_TOOLS | {"calculate", "transfer_to_human_agents"} == set(tools)
    for name in READ_TOOLS:
        assert tools[name].annotations.readOnlyHint is True
    for name in WRITE_TOOLS:
        assert tools[name].annotations.destructiveHint is True


async def test_read_tool_returns_shop_data():
    server, env = build_server()
    user = next(iter(env.tools.db.users.values()))
    async with Client(server) as client:
        result = await client.call_tool("find_user_id_by_email", {"email": user.email})
    assert result.content[0].text == user.user_id


async def test_unknown_order_is_a_tool_error_not_a_crash():
    server, _ = build_server()
    async with Client(server) as client:
        result = await client.call_tool(
            "get_order_details", {"order_id": "#NOPE"}, raise_on_error=False
        )
    assert result.is_error
    assert "Order not found" in result.content[0].text


async def test_writes_stay_in_the_session_copy():
    server, env = build_server()
    order_id = _pending_order_id(env)
    async with Client(server) as client:
        await client.call_tool(
            "cancel_pending_order", {"order_id": order_id, "reason": "no longer needed"}
        )
    assert env.tools.db.orders[order_id].status == "cancelled"
    _, fresh_env = build_server()  # a new session starts from the pinned DB again
    assert fresh_env.tools.db.orders[order_id].status == "pending"


async def test_policy_is_a_resource():
    server, _ = build_server()
    async with Client(server) as client:
        contents = await client.read_resource("shop://policy")
    assert contents[0].text.startswith("# Retail agent policy")
