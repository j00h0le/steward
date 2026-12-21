"""Cost guards for the public demo: a per-visitor rate limit and a daily spend cap.

Every chat turn records its model cost and a hash of the visitor's IP address.
Before a turn runs, the API refuses it when this visitor sent too many messages in
the last hour, or when the whole demo has spent its budget for the day (UTC).
Serverless instances don't share memory, so with DATABASE_URL the log lives in
Postgres next to the inbox; without it (tests, local runs) it lives in memory.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

SCHEMA = """
CREATE TABLE IF NOT EXISTS steward_usage (
    id         BIGSERIAL PRIMARY KEY,
    visitor    TEXT NOT NULL,                -- sha256 of the IP address, never the IP
    cost_usd   DOUBLE PRECISION NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS steward_usage_created_at ON steward_usage (created_at)
"""


@dataclass(frozen=True)
class Limits:
    messages_per_hour: int = int(os.getenv("STEWARD_MESSAGES_PER_HOUR", "30"))
    daily_budget_usd: float = float(os.getenv("STEWARD_DAILY_BUDGET_USD", "5"))


def visitor_id(ip: str) -> str:
    salt = os.getenv("STEWARD_VISITOR_SALT", "steward")
    return hashlib.sha256(f"{salt}:{ip}".encode()).hexdigest()[:32]


def start_of_day(now: datetime | None = None) -> datetime:
    now = now or datetime.now(UTC)
    return now.replace(hour=0, minute=0, second=0, microsecond=0)


class Usage(Protocol):
    def record(self, visitor: str, cost_usd: float) -> None: ...
    def messages_since(self, visitor: str, since: datetime) -> int: ...
    def spent_since(self, since: datetime) -> float: ...


@dataclass
class MemoryUsage:
    rows: list[tuple[str, float, datetime]] = field(default_factory=list)

    def record(self, visitor: str, cost_usd: float) -> None:
        self.rows.append((visitor, cost_usd, datetime.now(UTC)))

    def messages_since(self, visitor: str, since: datetime) -> int:
        return sum(1 for v, _, t in self.rows if v == visitor and t >= since)

    def spent_since(self, since: datetime) -> float:
        return sum(c for _, c, t in self.rows if t >= since)


class PostgresUsage:
    def __init__(self, pool: Any) -> None:
        self.pool = pool
        with pool.connection() as conn:
            conn.execute(SCHEMA)

    def record(self, visitor: str, cost_usd: float) -> None:
        with self.pool.connection() as conn:
            conn.execute(
                "INSERT INTO steward_usage (visitor, cost_usd) VALUES (%s, %s)",
                (visitor, cost_usd),
            )

    def messages_since(self, visitor: str, since: datetime) -> int:
        with self.pool.connection() as conn:
            row = conn.execute(
                "SELECT count(*) AS n FROM steward_usage WHERE visitor = %s AND created_at >= %s",
                (visitor, since),
            ).fetchone()
        return int(row["n"])

    def spent_since(self, since: datetime) -> float:
        with self.pool.connection() as conn:
            row = conn.execute(
                "SELECT coalesce(sum(cost_usd), 0) AS s FROM steward_usage WHERE created_at >= %s",
                (since,),
            ).fetchone()
        return float(row["s"])


def refusal(usage: Usage, visitor: str, limits: Limits) -> tuple[int, str] | None:
    """(HTTP status, message) when this turn must not run, else None."""
    if usage.spent_since(start_of_day()) >= limits.daily_budget_usd:
        return 503, (
            "The demo has used today's model budget. It opens again at 09:00 KST "
            "(midnight UTC). The recorded walkthrough and results are still up."
        )
    if usage.messages_since(visitor, datetime.now(UTC) - timedelta(hours=1)) >= (
        limits.messages_per_hour
    ):
        return 429, "You've sent a lot of messages in the last hour. Try again a bit later."
    return None
