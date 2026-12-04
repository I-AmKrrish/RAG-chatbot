"""SQLite-backed persistent conversation memory for DocMind."""
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ChatMemoryStore:
    """Manages persistent chat sessions and message history in a local SQLite database."""

    def __init__(self, db_path: str = "chat_history.db"):
        self.db_path = db_path
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    document_name TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    sources_json TEXT DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_session_id
                    ON messages(session_id, id);
                """
            )

    def create_session(self, title: str = "New Chat", document_name: str = "") -> str:
        session_id = uuid.uuid4().hex[:12]
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (id, title, document_name, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, title or "New Chat", document_name or "", now, now),
            )
        return session_id

    def list_sessions(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, title, document_name, created_at, updated_at
                FROM sessions
                ORDER BY updated_at DESC, rowid DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, title, document_name, created_at, updated_at FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
        return dict(row) if row else None

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        sources: Optional[List[str]] = None,
    ) -> None:
        now = _utc_now_iso()
        sources_json = json.dumps(sources or [], ensure_ascii=False)

        with self._connect() as conn:
            # Ensure session exists (defensive for caller edge cases)
            existing = conn.execute(
                "SELECT title FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO sessions (id, title, document_name, created_at, updated_at)
                    VALUES (?, ?, '', ?, ?)
                    """,
                    (session_id, "New Chat", now, now),
                )
                current_title = "New Chat"
            else:
                current_title = existing["title"]

            conn.execute(
                """
                INSERT INTO messages (session_id, role, content, sources_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, role, content, sources_json, now),
            )

            # Auto-title from the first user prompt
            new_title = current_title
            if role == "user" and current_title == "New Chat" and content.strip():
                snippet = " ".join(content.strip().split())
                new_title = (snippet[:48] + "...") if len(snippet) > 48 else snippet

            conn.execute(
                "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
                (new_title, now, session_id),
            )

    def get_messages(self, session_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT role, content, sources_json, created_at
                FROM messages
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()

        messages: List[Dict[str, Any]] = []
        for r in rows:
            try:
                sources = json.loads(r["sources_json"] or "[]")
            except json.JSONDecodeError:
                sources = []
            msg: Dict[str, Any] = {
                "role": r["role"],
                "content": r["content"],
                "created_at": r["created_at"],
            }
            if sources:
                msg["sources"] = sources
            messages.append(msg)
        return messages

    def clear_session(self, session_id: str) -> None:
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            conn.execute(
                "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
                ("New Chat", now, session_id),
            )

    def delete_session(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
