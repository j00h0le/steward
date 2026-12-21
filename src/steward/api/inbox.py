"""The operator's inbox: refunds waiting for approval and handoffs to a person.

The paused conversation itself lives in the LangGraph checkpointer; this table
only lists what an operator needs to look at, so the console needs one query.
"""

from __future__ import annotations

import itertools
import json
from datetime import UTC, datetime
from typing import Any, Protocol

SCHEMA = """
CREATE TABLE IF NOT EXISTS steward_inbox (
    id          BIGSERIAL PRIMARY KEY,
    thread_id   TEXT NOT NULL,
    kind        TEXT NOT NULL,              -- 'approval' or 'handoff'
    payload     JSONB NOT NULL,
    status      TEXT NOT NULL,              -- 'pending', 'approved', 'denied', 'closed'
    note        TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    resolved_at TIMESTAMPTZ
)
"""


class Inbox(Protocol):
    def add(self, thread_id: str, kind: str, payload: dict) -> dict: ...
    def get(self, item_id: int) -> dict | None: ...
    def resolve(self, item_id: int, status: str, note: str | None) -> dict | None: ...
    def recent(self, limit: int = 50) -> list[dict]: ...


class MemoryInbox:
    def __init__(self) -> None:
        self.items: dict[int, dict] = {}
        self._ids = itertools.count(1)

    def add(self, thread_id: str, kind: str, payload: dict) -> dict:
        item_id = next(self._ids)
        status = "pending" if kind == "approval" else "open"
        self.items[item_id] = {
            "id": item_id,
            "thread_id": thread_id,
            "kind": kind,
            "payload": payload,
            "status": status,
            "note": None,
            "created_at": datetime.now(UTC).isoformat(),
            "resolved_at": None,
        }
        return self.items[item_id]

    def get(self, item_id: int) -> dict | None:
        return self.items.get(item_id)

    def resolve(self, item_id: int, status: str, note: str | None) -> dict | None:
        item = self.items.get(item_id)
        if item is None or item["status"] not in ("pending", "open"):
            return None
        item.update(status=status, note=note, resolved_at=datetime.now(UTC).isoformat())
        return item

    def recent(self, limit: int = 50) -> list[dict]:
        return sorted(self.items.values(), key=lambda i: -i["id"])[:limit]


class PostgresInbox:
    COLUMNS = "id, thread_id, kind, payload, status, note, created_at, resolved_at"

    def __init__(self, pool: Any) -> None:
        self.pool = pool
        with pool.connection() as conn:
            conn.execute(SCHEMA)

    @staticmethod
    def _row(row: dict | None) -> dict | None:
        if row is None:
            return None
        return {
            **row,
            "created_at": row["created_at"].isoformat(),
            "resolved_at": row["resolved_at"].isoformat() if row["resolved_at"] else None,
        }

    def add(self, thread_id: str, kind: str, payload: dict) -> dict:
        status = "pending" if kind == "approval" else "open"
        with self.pool.connection() as conn:
            row = conn.execute(
                f"INSERT INTO steward_inbox (thread_id, kind, payload, status) "
                f"VALUES (%s, %s, %s, %s) RETURNING {self.COLUMNS}",
                (thread_id, kind, json.dumps(payload), status),
            ).fetchone()
        return self._row(row)

    def get(self, item_id: int) -> dict | None:
        with self.pool.connection() as conn:
            row = conn.execute(
                f"SELECT {self.COLUMNS} FROM steward_inbox WHERE id = %s", (item_id,)
            ).fetchone()
        return self._row(row)

    def resolve(self, item_id: int, status: str, note: str | None) -> dict | None:
        # The status check makes a double click (or two operators) resolve only once.
        with self.pool.connection() as conn:
            row = conn.execute(
                f"UPDATE steward_inbox SET status = %s, note = %s, resolved_at = now() "
                f"WHERE id = %s AND status IN ('pending', 'open') RETURNING {self.COLUMNS}",
                (status, note, item_id),
            ).fetchone()
        return self._row(row)

    def recent(self, limit: int = 50) -> list[dict]:
        with self.pool.connection() as conn:
            rows = conn.execute(
                f"SELECT {self.COLUMNS} FROM steward_inbox ORDER BY id DESC LIMIT %s", (limit,)
            ).fetchall()
        return [self._row(r) for r in rows]
