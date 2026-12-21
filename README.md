# steward

A guarded customer service agent: the model proposes, code and humans countersign.

Steward is a customer service agent for an online shop that takes real actions
(cancel, return, exchange, change address). It is built and measured on the
retail domain of [τ-bench 2.0](https://github.com/sierra-research/tau2-bench)
(Sierra, MIT): its shop database, policy, tasks and scorer.

> Status: week 1 of 4. Scaffold, τ-bench baseline, LangGraph agent wrapper and
> MCP server are in place. The policy guard and operator approval come in week 2.

## Quick start

```bash
git clone --recurse-submodules https://github.com/j00h0le/steward
cd steward
uv sync                      # Python 3.12, installs the pinned τ-bench
cp .env.example .env         # then put your ANTHROPIC_API_KEY in .env
uv run pytest                # offline tests, no API calls
```

## Run the evals

```bash
# τ-bench's built-in tool-calling agent on the 20-task dev set, English
uv run steward-eval run --agent baseline --language en --split train --num-tasks 20

# the same 20 tasks in Korean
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
replace τ-bench's default OpenAI judges, so these scores are **not comparable
with the public τ-bench leaderboard**.

**Splits.** τ-bench ships a retail train/test split (74/40 tasks). The Korean
pack publishes 50 tasks without a split, so the English split is applied through
the shared task id (28 train / 22 test). Dev and test sets use only tasks that
exist in both languages, so English and Korean scores cover the same tasks.

## Tracing (Langfuse)

Put `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL` in `.env`
and every eval run is traced; without them tracing is off. Each simulated
conversation is one trace, `run-retail-task`, holding every agent model call
(`generate-agent-reply`), each shop tool call with its result, the simulated
customer (`simulate-customer`) and the judges (`grade-*`), with the τ-bench reward
as the `task_success` score. A run's traces share a session (the run name) and are
tagged by agent and language, in the `eval` environment. See `src/steward/tracing.py`.

The repo also ships Langfuse's agent skill (`.claude/skills/langfuse`, MIT, from
[langfuse/skills](https://github.com/langfuse/skills)) so Claude Code sessions in
this repo follow Langfuse's current docs and best practices.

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
  agents/langgraph_agent.py  LangGraph graph wrapped as a τ-bench agent
  mcp/retail_server.py     FastMCP server for the retail tools
  eval/runner.py           run τ-bench, compute pass^k, cost and time
  eval/cli.py              steward-eval command
  tracing.py               Langfuse tracing for eval runs (on when keys are set)
vendor/tau2-bench/         τ-bench 2.0, pinned as a git submodule
results/                   one JSON summary per eval run
```

Naming: Sierra's repository is still called `tau2-bench`, and the CLI and package
are `tau2`. Release 2.0 (pinned here) follows τ²-bench and τ³-bench (v1.0) and is
the first with the Korean tasks.

## Stack

Python 3.12 · τ-bench 2.0 · LangGraph 1.3.5 · langchain-anthropic 1.9.2 ·
FastMCP 3.4 · langchain-mcp-adapters 0.3.2 · Langfuse · pytest, ruff, GitHub Actions · uv

FastMCP is on 3.4, not 4.x: FastMCP 4 needs `mcp` 2.x, while
langchain-mcp-adapters 0.3.2 still needs `mcp` < 2.
