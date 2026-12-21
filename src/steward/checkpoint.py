"""Where paused conversations are saved: Postgres (Supabase) or memory.

An operator may answer a refund approval minutes or hours later, after the API
server restarted. LangGraph's Postgres checkpointer keeps every conversation's
state, including the pending interrupt(), so the run resumes exactly where it
paused. Without DATABASE_URL, state lives in memory (tests, local runs).

Supabase: use the *session pooler* connection string (IPv4, port 5432). The
transaction pooler (port 6543) does not keep prepared statements, so we turn them
off too (prepare_threshold=0) to be safe on either.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver


@contextmanager
def open_checkpointer(database_url: str | None = None) -> Iterator[BaseCheckpointSaver]:
    url = database_url if database_url is not None else os.getenv("DATABASE_URL", "")
    if not url:
        yield InMemorySaver()
        return

    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    with ConnectionPool(
        conninfo=url,
        min_size=1,
        max_size=5,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
    ) as pool:
        saver = PostgresSaver(pool)
        saver.setup()  # creates or migrates the checkpoint tables; safe to repeat
        yield saver
