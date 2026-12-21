"""FastMCP server exposing τ²-bench's 16 retail tools over a private copy of the shop.

Each server process loads a fresh copy of the retail database, so a Claude
Desktop session (stdio, one process per session) can cancel or return orders
without touching anyone else's data or the benchmark files on disk.

Run:  uv run steward-mcp            (stdio, for Claude Desktop)
"""

from __future__ import annotations

from fastmcp import FastMCP
from fastmcp.tools import Tool as MCPTool
from mcp.types import ToolAnnotations
from tau2.domains.retail.environment import get_environment
from tau2.environment.environment import Environment
from tau2.environment.toolkit import ToolType


def build_server(env: Environment | None = None) -> tuple[FastMCP, Environment]:
    """Create the MCP server and the environment (database copy) it serves."""
    env = env or get_environment()  # loads a fresh RetailDB from the pinned JSON
    toolkit = env.tools
    server = FastMCP(
        name="steward-retail",
        instructions=(
            "Tools for an online shop's customer service. Authenticate the customer "
            "before looking up or changing their orders, follow the policy resource "
            "shop://policy, and get explicit yes/no confirmation before any write."
        ),
    )

    for tool in env.get_tools():
        kind = toolkit.tool_type(tool.name)
        server.add_tool(
            MCPTool.from_function(
                tool._func,  # bound method on this process's toolkit and DB copy
                name=tool.name,
                tags={kind.value},
                annotations=ToolAnnotations(
                    readOnlyHint=kind == ToolType.READ,
                    destructiveHint=kind == ToolType.WRITE,
                    idempotentHint=kind == ToolType.READ,
                    openWorldHint=False,
                ),
            )
        )

    @server.resource("shop://policy", name="policy", mime_type="text/markdown")
    def policy() -> str:
        """The retail customer service policy the agent must follow."""
        return env.get_policy()

    return server, env


def main() -> None:
    server, _ = build_server()
    server.run()


if __name__ == "__main__":
    main()
