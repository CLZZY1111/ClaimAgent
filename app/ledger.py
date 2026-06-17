"""模拟资金账本（SQLite）。

演示资金池余额与赔付流水，并提供两个后端关键能力：
  - 幂等：同一 claim_id 只处理一次，防止重复赔付（防重放）
  - 可查：池子余额、每笔赔付有据可查
"""

from __future__ import annotations

import sqlite3
from datetime import datetime

from .config import settings


class Ledger:
    def __init__(self, db_path: str | None = None):
        self.conn = sqlite3.connect(db_path or settings.ledger_db, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init()

    def _init(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS pool (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                balance REAL NOT NULL
            );
            INSERT OR IGNORE INTO pool (id, balance) VALUES (1, 0);

            CREATE TABLE IF NOT EXISTS entries (
                claim_id   TEXT PRIMARY KEY,
                policy_id  TEXT NOT NULL,
                kind       TEXT NOT NULL,      -- premium | payout
                amount     REAL NOT NULL,
                verdict    TEXT,
                created_at TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    def already_processed(self, claim_id: str) -> bool:
        cur = self.conn.execute("SELECT 1 FROM entries WHERE claim_id = ?", (claim_id,))
        return cur.fetchone() is not None

    def balance(self) -> float:
        return self.conn.execute("SELECT balance FROM pool WHERE id = 1").fetchone()["balance"]

    def add_premium(self, policy_id: str, amount: float) -> None:
        self.conn.execute("UPDATE pool SET balance = balance + ? WHERE id = 1", (amount,))
        self.conn.execute(
            "INSERT INTO entries (claim_id, policy_id, kind, amount, verdict, created_at) "
            "VALUES (?, ?, 'premium', ?, NULL, ?)",
            (f"premium-{policy_id}-{datetime.utcnow().timestamp()}", policy_id, amount,
             datetime.utcnow().isoformat()),
        )
        self.conn.commit()

    def record_decision(self, claim_id: str, policy_id: str, verdict: str, payout: float) -> None:
        """记录一次理赔结果。仅 auto_approve 实际从池中扣款。"""

        if verdict == "auto_approve" and payout > 0:
            self.conn.execute("UPDATE pool SET balance = balance - ? WHERE id = 1", (payout,))
        self.conn.execute(
            "INSERT INTO entries (claim_id, policy_id, kind, amount, verdict, created_at) "
            "VALUES (?, ?, 'payout', ?, ?, ?)",
            (claim_id, policy_id, payout, verdict, datetime.utcnow().isoformat()),
        )
        self.conn.commit()

    def flows(self) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM entries ORDER BY created_at").fetchall()
        return [dict(r) for r in rows]
