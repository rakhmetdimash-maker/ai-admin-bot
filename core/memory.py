"""SQLite storage for conversation history, separate lead drafts, mute state, and lead queue/dedup."""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from core.schemas import LeadData


class ConversationMemory:
    """Persistent SQLite storage isolated from messenger channels."""

    def __init__(
        self,
        db_path: Path | str = Path("data/bot.db"),
        *,
        max_stored_messages_per_user: int = 50,
    ) -> None:
        self.db_path = Path(db_path)
        self.max_stored_messages_per_user = max_stored_messages_per_user
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout = 15000;")
            with conn:
                yield conn
        finally:
            conn.close()

    @contextmanager
    def _connect_immediate(self) -> Iterator[sqlite3.Connection]:
        """Open an explicit BEGIN IMMEDIATE transaction to prevent check-then-insert races."""
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout = 15000;")
            conn.execute("BEGIN IMMEDIATE;")
            try:
                yield conn
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            if str(self.db_path) != ":memory:":
                conn.execute("PRAGMA journal_mode = WAL;")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    channel TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    text TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_messages_user
                    ON messages (channel, user_id, id DESC);

                CREATE TABLE IF NOT EXISTS lead_drafts (
                    channel TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    name TEXT,
                    phone TEXT,
                    service TEXT,
                    preferred_time TEXT,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (channel, user_id)
                );

                CREATE TABLE IF NOT EXISTS chat_states (
                    channel TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    is_muted INTEGER NOT NULL DEFAULT 0,
                    escalation_reason TEXT,
                    client_name TEXT,
                    username TEXT,
                    phone TEXT,
                    muted_at TEXT,
                    PRIMARY KEY (channel, user_id)
                );

                CREATE TABLE IF NOT EXISTS lead_submissions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dedup_key TEXT NOT NULL UNIQUE,
                    channel TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT,
                    created_at TEXT NOT NULL,
                    sent_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_lead_submissions_status
                    ON lead_submissions (status, created_at);
                """
            )

    # --- Conversation History (window of last N messages) ---

    def add_message(
        self,
        channel: str,
        user_id: str,
        role: str,
        text: str,
        created_at: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO messages (channel, user_id, role, text, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (channel, user_id, role, text, created_at),
            )
            if self.max_stored_messages_per_user > 0:
                conn.execute(
                    """
                    DELETE FROM messages
                    WHERE channel = ? AND user_id = ?
                      AND id NOT IN (
                          SELECT id FROM messages
                          WHERE channel = ? AND user_id = ?
                          ORDER BY id DESC
                          LIMIT ?
                      )
                    """,
                    (
                        channel,
                        user_id,
                        channel,
                        user_id,
                        self.max_stored_messages_per_user,
                    ),
                )

    def get_recent_messages(
        self,
        channel: str,
        user_id: str,
        limit: int = 10,
    ) -> list[dict[str, str]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT role, text, created_at
                FROM messages
                WHERE channel = ? AND user_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (channel, user_id, limit),
            ).fetchall()
        return [
            {"role": r["role"], "text": r["text"], "created_at": r["created_at"]}
            for r in reversed(rows)
        ]

    # --- Separate Lead Draft Storage ---

    def get_draft(self, channel: str, user_id: str) -> LeadData:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT name, phone, service, preferred_time
                FROM lead_drafts
                WHERE channel = ? AND user_id = ?
                """,
                (channel, user_id),
            ).fetchone()
        if row is None:
            return LeadData()
        return LeadData(
            name=row["name"],
            phone=row["phone"],
            service=row["service"],
            preferred_time=row["preferred_time"],
        )

    def save_draft(
        self,
        channel: str,
        user_id: str,
        draft: LeadData,
        updated_at: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO lead_drafts (channel, user_id, name, phone, service, preferred_time, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(channel, user_id) DO UPDATE SET
                    name = excluded.name,
                    phone = excluded.phone,
                    service = excluded.service,
                    preferred_time = excluded.preferred_time,
                    updated_at = excluded.updated_at
                """,
                (
                    channel,
                    user_id,
                    draft.name,
                    draft.phone,
                    draft.service,
                    draft.preferred_time,
                    updated_at,
                ),
            )

    def clear_draft(self, channel: str, user_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM lead_drafts WHERE channel = ? AND user_id = ?",
                (channel, user_id),
            )

    # --- Human Handoff / Mute State ---

    def is_muted(self, channel: str, user_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT is_muted FROM chat_states WHERE channel = ? AND user_id = ?",
                (channel, user_id),
            ).fetchone()
        return bool(row and row["is_muted"])

    def set_muted(
        self,
        channel: str,
        user_id: str,
        *,
        reason: str,
        muted_at: str,
        client_name: str | None = None,
        username: str | None = None,
        phone: str | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO chat_states (
                    channel, user_id, is_muted, escalation_reason,
                    client_name, username, phone, muted_at
                )
                VALUES (?, ?, 1, ?, ?, ?, ?, ?)
                ON CONFLICT(channel, user_id) DO UPDATE SET
                    is_muted = 1,
                    escalation_reason = excluded.escalation_reason,
                    client_name = COALESCE(excluded.client_name, chat_states.client_name),
                    username = COALESCE(excluded.username, chat_states.username),
                    phone = COALESCE(excluded.phone, chat_states.phone),
                    muted_at = excluded.muted_at
                """,
                (channel, user_id, reason, client_name, username, phone, muted_at),
            )

    def unmute(self, channel: str, user_id: str) -> bool:
        with self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE chat_states
                SET is_muted = 0
                WHERE channel = ? AND user_id = ? AND is_muted = 1
                """,
                (channel, user_id),
            )
            conn.execute(
                "DELETE FROM lead_drafts WHERE channel = ? AND user_id = ?",
                (channel, user_id),
            )
            return cursor.rowcount > 0

    def list_muted(self, channel: str | None = None) -> list[dict[str, Any]]:
        query = """
            SELECT channel, user_id, escalation_reason, client_name, username, phone, muted_at
            FROM chat_states
            WHERE is_muted = 1
        """
        params: tuple[Any, ...] = ()
        if channel:
            query += " AND channel = ?"
            params = (channel,)
        query += " ORDER BY muted_at DESC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    # --- Lead Deduplication & Pending Retry Queue (single table) ---

    def get_latest_submission(
        self,
        channel: str,
        user_id: str,
        *,
        now: datetime,
        window_minutes: int = 24 * 60,
    ) -> dict[str, Any] | None:
        """Return the latest submitted lead payload for `(channel, user_id)` within `window_minutes`."""
        import json

        cutoff = (now - timedelta(minutes=window_minutes)).isoformat()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT payload_json, created_at
                FROM lead_submissions
                WHERE channel = ? AND user_id = ? AND created_at >= ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (channel, user_id, cutoff),
            ).fetchone()
        if row is None:
            return None
        try:
            data = json.loads(row["payload_json"])
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def register_lead_submission(
        self,
        *,
        channel: str,
        user_id: str,
        phone: str,
        service: str,
        preferred_time: str,
        payload_json: str,
        now: datetime,
        window_minutes: int = 60,
    ) -> tuple[int | None, bool]:
        """Atomically insert a new lead submission unless the same user already submitted
        identical `(phone, service, preferred_time)` within `window_minutes`.

        Returns `(submission_id, is_duplicate)`.
        """
        import json
        import uuid

        cutoff = (now - timedelta(minutes=window_minutes)).isoformat()
        norm_phone = phone.strip()
        norm_service = service.strip().lower()
        norm_time = " ".join(preferred_time.strip().lower().split())

        exact_sig = hashlib.sha256(
            "|".join(
                [
                    channel.strip().lower(),
                    user_id.strip(),
                    norm_phone,
                    norm_service,
                    norm_time,
                ]
            ).encode("utf-8")
        ).hexdigest()

        with self._connect_immediate() as conn:
            existing = conn.execute(
                """
                SELECT id FROM lead_submissions
                WHERE (dedup_key = ? OR dedup_key LIKE ?)
                  AND created_at >= ?
                LIMIT 1
                """,
                (exact_sig, f"{exact_sig}:%", cutoff),
            ).fetchone()
            if existing is not None:
                return None, True

            recent_rows = conn.execute(
                """
                SELECT payload_json FROM lead_submissions
                WHERE channel = ? AND user_id = ? AND created_at >= ?
                """,
                (channel, user_id, cutoff),
            ).fetchall()
            for row in recent_rows:
                try:
                    prev = json.loads(row["payload_json"])
                except Exception:
                    continue
                prev_phone = str(prev.get("phone", "")).strip()
                prev_service = str(prev.get("service", "")).strip().lower()
                prev_time = " ".join(str(prev.get("preferred_time", "")).strip().lower().split())
                if (
                    prev_phone == norm_phone
                    and prev_service == norm_service
                    and prev_time == norm_time
                ):
                    return None, True

            dedup_key = f"{exact_sig}:{int(now.timestamp())}:{uuid.uuid4().hex[:8]}"
            cursor = conn.execute(
                """
                INSERT INTO lead_submissions (
                    dedup_key, channel, user_id, payload_json, status, attempts, created_at
                )
                VALUES (?, ?, ?, ?, 'pending', 0, ?)
                """,
                (dedup_key, channel, user_id, payload_json, now.isoformat()),
            )
            return int(cursor.lastrowid), False

    def mark_submission_sent(self, submission_id: int, sent_at: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE lead_submissions
                SET status = 'sent', attempts = attempts + 1, last_error = NULL, sent_at = ?
                WHERE id = ?
                """,
                (sent_at, submission_id),
            )

    def mark_submission_failed(self, submission_id: int, error_msg: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE lead_submissions
                SET status = 'pending', attempts = attempts + 1, last_error = ?
                WHERE id = ?
                """,
                (error_msg[:500], submission_id),
            )

    def get_pending_submissions(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, channel, user_id, payload_json, attempts, last_error, created_at
                FROM lead_submissions
                WHERE status = 'pending'
                ORDER BY id ASC
                """
            ).fetchall()
        return [dict(r) for r in rows]
