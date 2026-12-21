# steward

A guarded customer service agent: the model proposes, code and humans countersign.

Steward is a customer service agent for an online shop that takes real actions
(cancel, return, exchange, change address). It is built and measured on the
retail domain of [τ²-bench](https://github.com/sierra-research/tau2-bench)
(Sierra, MIT): its shop database, policy, tasks and scorer.

> Status: week 1 of 4. Scaffold, τ²-bench baseline, LangGraph agent wrapper and
> MCP server are in place. The policy guard and operator approval come in week 2.

## Quick start

```bash
git clone --recurse-submodules https://github.com/j00h0le/steward
cd steward
uv sync                      # Python 3.12, installs the pinned τ²-bench
cp .env.example .env         # then put your ANTHROPIC_API_KEY in .env
uv run pytest                # offline tests, no API calls
```

## Run the evals

```bash
# τ²-bench's built-in tool-calling agent, first 20 dev tasks, English
uv run steward-eval run --agent baseline --language en --split train --num-tasks 20

# same tasks in Korean
uv run steward-eval run --agent baseline --language ko --split train --num-tasks 20

# our LangGraph agent on one task (the wrapper smoke test)
uv run steward-eval run --agent langgraph --task-id 0 --concurrency 1

# print every saved result as a table
uv run steward-eval report
```

Summaries are written to `results/` (committed); full trajectories go to `runs/`
(gitignored). `--split test` is the held-out set: only use it for final numbers.

**Fair comparison.** Every agent runs with the same `RunProfile`
(`src/steward/settings.py`): Claude Sonnet 5.5 as the agent, Claude Haiku 5.5 as
the simulated customer and as both judges, thinking off, seed 300. The judges
replace τ²-bench's default OpenAI judges, so these scores are **not comparable
with the public τ²-bench leaderboard**.

**Splits.** τ²-bench ships a retail train/test split (74/40 tasks). The Korean
pack publishes 50 tasks without a split, so the English split is applied through
the shared task id (28 train / 22 test).

## Use the shop from Claude Desktop (MCP)

`steward-mcp` serves the 16 retail tools over stdio with a fresh copy of the
shop database per session, plus the policy as the `shop://policy` resource. Add
this to `claude_desktop_config.json` (use the absolute path of your clone):

```json
{
  "mcpServers": {
    "steward-retail": {
      "command": "uv",
      "args": ["run", "--directory", "/absolute/path/to/steward", "steward-mcp"]
    }
  }
}
```

Try: "Find the user with email noah.brown7922@example.com and show their orders."

## Layout

```
src/steward/
  settings.py              models and the shared RunProfile, loaded from .env
  agents/langgraph_agent.py  LangGraph graph wrapped as a τ²-bench agent
  mcp/retail_server.py     FastMCP server for the retail tools
  eval/runner.py           run τ²-bench, compute pass^k, cost and time
  eval/cli.py              steward-eval command
  tracing.py               optional Langfuse tracing
vendor/tau2-bench/         τ²-bench 2.0, pinned as a git submodule
results/                   one JSON summary per eval run
```

## Stack

Python 3.12 · τ²-bench 2.0 · LangGraph 1.3.5 · langchain-anthropic 1.9.2 ·
FastMCP 3.4 · langchain-mcp-adapters 0.3.2 · Langfuse · pytest, ruff, GitHub Actions · uv

FastMCP is on 3.4, not 4.x: FastMCP 4 needs `mcp` 2.x, while
langchain-mcp-adapters 0.3.2 still needs `mcp` < 2.
