"""Back-office operations used by the support agent's tools.

Unlike the SQL analyst (read-only), these functions write to the operational
``support_tickets`` and ``refunds`` tables. Refunds move money, so the graph
only calls ``issue_refund`` after a human approves it (see graph.refund_approval).
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class SupportDesk:
    db_path: Path

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def order_summary(self, order_id: int) -> dict | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT o.order_id, o.order_date, o.status,
                       ROUND(SUM(i.quantity * i.unit_price * (1 - i.discount)), 2) AS total_eur,
                       COALESCE((SELECT SUM(amount_eur) FROM refunds r
                                 WHERE r.order_id = o.order_id), 0) AS refunded_eur
                FROM orders o JOIN order_items i ON i.order_id = o.order_id
                WHERE o.order_id = ?
                GROUP BY o.order_id
                """,
                (order_id,),
            ).fetchone()
        if row is None:
            return None
        keys = ("order_id", "order_date", "status", "total_eur", "refunded_eur")
        return dict(zip(keys, row))

    def create_ticket(
        self, subject: str, description: str, priority: str = "normal", order_id: int | None = None
    ) -> int:
        if priority not in ("low", "normal", "high"):
            priority = "normal"
        with closing(self._connect()) as conn, conn:
            cur = conn.execute(
                "INSERT INTO support_tickets (order_id, subject, description, priority, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (order_id, subject[:200], description[:2000], priority, _now()),
            )
            return int(cur.lastrowid)

    def check_refund(self, order_id: int, amount_eur: float) -> str | None:
        """Return a reason the refund is invalid, or None if it can be issued."""
        order = self.order_summary(order_id)
        if order is None:
            return f"Order {order_id} does not exist."
        if amount_eur <= 0:
            return "Refund amount must be positive."
        if order["status"] == "cancelled":
            return f"Order {order_id} was cancelled; nothing was charged."
        remaining = round(order["total_eur"] - order["refunded_eur"], 2)
        if amount_eur > remaining + 1e-9:
            return f"Amount exceeds the refundable balance of {remaining:.2f} EUR."
        return None

    def issue_refund(self, order_id: int, amount_eur: float, reason: str, approved_by: str) -> int:
        problem = self.check_refund(order_id, amount_eur)
        if problem:
            raise ValueError(problem)
        with closing(self._connect()) as conn, conn:
            cur = conn.execute(
                "INSERT INTO refunds (order_id, amount_eur, reason, approved_by, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (order_id, round(amount_eur, 2), reason[:500], approved_by, _now()),
            )
            return int(cur.lastrowid)
