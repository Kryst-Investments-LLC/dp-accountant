"""Per-user epsilon ledger.

Stores spend events in a SQLite database (file path from `DP_LEDGER_PATH`,
defaults to `/data/dp-ledger.sqlite3`). Sums are computed on the fly because
DP composition is additive in epsilon (gaussian RDP composition is summed at
spend time and converted back to (eps, delta) per-request).
"""
from __future__ import annotations

import os
import secrets
import sqlite3
import threading
from dataclasses import dataclass
from datetime import UTC, datetime

from .schemas import LedgerEntry

_LEDGER_LOCK = threading.Lock()
_DEFAULT_PATH = os.environ.get("DP_LEDGER_PATH", "/data/dp-ledger.sqlite3")
_BUDGET = float(os.environ.get("DP_USER_YEARLY_BUDGET", "10.0"))


@dataclass(frozen=True)
class BudgetSnapshot:
    user_id: str
    epsilon_spent: float
    epsilon_budget: float

    @property
    def epsilon_remaining(self) -> float:
        return max(0.0, self.epsilon_budget - self.epsilon_spent)


def _connect(path: str | None = None) -> sqlite3.Connection:
    target = path or _DEFAULT_PATH
    parent = os.path.dirname(target)
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(target, isolation_level=None, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS dp_ledger (
            receipt_id     TEXT PRIMARY KEY,
            user_id        TEXT NOT NULL,
            epsilon        REAL NOT NULL,
            delta          REAL NOT NULL,
            mechanism_kind TEXT NOT NULL,
            purpose        TEXT NOT NULL,
            ts             TEXT NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_user ON dp_ledger(user_id)")
    return conn


def get_budget(user_id: str, *, path: str | None = None) -> BudgetSnapshot:
    conn = _connect(path)
    try:
        with _LEDGER_LOCK:
            row = conn.execute(
                "SELECT COALESCE(SUM(epsilon), 0.0) FROM dp_ledger WHERE user_id = ?",
                (user_id,),
            ).fetchone()
    finally:
        conn.close()
    spent = float(row[0]) if row else 0.0
    return BudgetSnapshot(user_id=user_id, epsilon_spent=spent, epsilon_budget=_BUDGET)


def record_spend(
    *,
    user_id: str,
    epsilon: float,
    delta: float,
    mechanism_kind: str,
    purpose: str,
    path: str | None = None,
) -> tuple[BudgetSnapshot, str]:
    """Atomically check budget and append a ledger entry; raises if over budget."""
    receipt_id = secrets.token_hex(16)
    ts = datetime.now(tz=UTC).isoformat()
    conn = _connect(path)
    try:
        with _LEDGER_LOCK:
            conn.execute("BEGIN IMMEDIATE")
            spent = float(
                conn.execute(
                    "SELECT COALESCE(SUM(epsilon), 0.0) FROM dp_ledger WHERE user_id = ?",
                    (user_id,),
                ).fetchone()[0]
            )
            if spent + epsilon > _BUDGET:
                conn.execute("ROLLBACK")
                raise BudgetExceeded(
                    f"user {user_id!r} budget exceeded: spent={spent:.4f} + req={epsilon:.4f} > {_BUDGET:.4f}"
                )
            conn.execute(
                "INSERT INTO dp_ledger (receipt_id, user_id, epsilon, delta, mechanism_kind, purpose, ts) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (receipt_id, user_id, epsilon, delta, mechanism_kind, purpose, ts),
            )
            conn.execute("COMMIT")
    finally:
        conn.close()
    return BudgetSnapshot(user_id=user_id, epsilon_spent=spent + epsilon, epsilon_budget=_BUDGET), receipt_id


def list_entries(user_id: str, *, path: str | None = None, limit: int = 100) -> list[LedgerEntry]:
    conn = _connect(path)
    try:
        with _LEDGER_LOCK:
            rows = conn.execute(
                "SELECT receipt_id, user_id, epsilon, delta, mechanism_kind, purpose, ts "
                "FROM dp_ledger WHERE user_id = ? ORDER BY ts DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
    finally:
        conn.close()
    return [
        LedgerEntry(
            receipt_id=r[0],
            user_id=r[1],
            epsilon=r[2],
            delta=r[3],
            mechanism_kind=r[4],
            purpose=r[5],
            timestamp=r[6],
        )
        for r in rows
    ]


class BudgetExceeded(RuntimeError):
    pass


__all__ = ["BUDGET_DEFAULT", "BudgetExceeded", "BudgetSnapshot", "get_budget", "list_entries", "record_spend"]
BUDGET_DEFAULT = _BUDGET
