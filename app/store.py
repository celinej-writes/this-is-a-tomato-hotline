"""SQLite persistence for the Character Hotline.

Four tables keep the whole state of the product:
  readers    one row per caller (name, reading position, relationship)
  memories   things the character learned in earlier calls
  calls      one row per call, for the author-facing log
  callbacks  outbound calls the character promised to make

A reader's place in the book is two values, because the novel can be read from
either end: `progress_chapter` (1..40) and `reading_direction`
(`forward` = 1 → 40, `backward` = 40 → 1). See app/reading.py.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

from .reading import ReadingPosition, normalize_direction

_SCHEMA = """
CREATE TABLE IF NOT EXISTS readers (
    phone             TEXT PRIMARY KEY,
    name              TEXT,
    progress_chapter  INTEGER NOT NULL DEFAULT 0,
    reading_direction TEXT NOT NULL DEFAULT 'forward',
    relationship      TEXT NOT NULL DEFAULT 'stranger',
    return_calls      INTEGER NOT NULL DEFAULT 0,
    first_seen        TEXT NOT NULL,
    last_seen         TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS memories (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    phone      TEXT NOT NULL,
    text       TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memories_phone ON memories(phone);
CREATE TABLE IF NOT EXISTS calls (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    call_sid    TEXT,
    phone       TEXT NOT NULL,
    started_at  TEXT NOT NULL,
    ended_at    TEXT,
    turns       INTEGER NOT NULL DEFAULT 0,
    summary     TEXT
);
CREATE TABLE IF NOT EXISTS callbacks (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    phone      TEXT NOT NULL,
    due_at     TEXT NOT NULL,
    topic      TEXT,
    status     TEXT NOT NULL DEFAULT 'scheduled',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_callbacks_due ON callbacks(status, due_at);
"""


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class Reader:
    phone: str
    name: str | None
    progress_chapter: int
    relationship: str
    return_calls: int
    first_seen: str
    last_seen: str
    reading_direction: str = "forward"

    @property
    def is_new(self) -> bool:
        return self.return_calls == 0

    def position(self, total: int = 40) -> ReadingPosition:
        return ReadingPosition(
            chapter=self.progress_chapter,
            direction=self.reading_direction,
            total=total,
        )


class Store:
    """Thread-safe wrapper around a single SQLite file.

    The service is small on purpose: one process, one file, and a lock. That is
    enough for a hackathon deployment and keeps the demo dependency-free.
    """

    def __init__(self, path: str | Path):
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._migrate()
            self._conn.commit()

    def _migrate(self) -> None:
        """Add columns introduced after a database was first created."""
        columns = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(readers)").fetchall()
        }
        if "reading_direction" not in columns:
            self._conn.execute(
                "ALTER TABLE readers ADD COLUMN reading_direction TEXT NOT NULL DEFAULT 'forward'"
            )

    # -- readers ---------------------------------------------------------
    def get_or_create_reader(self, phone: str) -> Reader:
        with self._lock:
            now = utcnow().isoformat()
            row = self._conn.execute(
                "SELECT * FROM readers WHERE phone = ?", (phone,)
            ).fetchone()
            if row is None:
                self._conn.execute(
                    "INSERT INTO readers (phone, first_seen, last_seen) VALUES (?, ?, ?)",
                    (phone, now, now),
                )
                self._conn.commit()
                row = self._conn.execute(
                    "SELECT * FROM readers WHERE phone = ?", (phone,)
                ).fetchone()
            else:
                self._conn.execute(
                    "UPDATE readers SET last_seen = ? WHERE phone = ?", (now, phone)
                )
                self._conn.commit()
            return Reader(
                phone=row["phone"],
                name=row["name"],
                progress_chapter=row["progress_chapter"],
                relationship=row["relationship"],
                return_calls=row["return_calls"],
                first_seen=row["first_seen"],
                last_seen=row["last_seen"],
                reading_direction=row["reading_direction"] or "forward",
            )

    def update_reader(self, phone: str, **fields: Any) -> Reader:
        # A tool can be the first thing that touches a number, so make sure the
        # row exists before updating it.
        self.get_or_create_reader(phone)
        allowed = {
            "name",
            "progress_chapter",
            "reading_direction",
            "relationship",
            "return_calls",
        }
        updates = {k: v for k, v in fields.items() if k in allowed and v is not None}
        if "reading_direction" in updates:
            updates["reading_direction"] = normalize_direction(updates["reading_direction"])
        if "progress_chapter" in updates:
            updates["progress_chapter"] = max(0, int(updates["progress_chapter"]))
        if updates:
            assignments = ", ".join(f"{k} = ?" for k in updates)
            values = list(updates.values()) + [utcnow().isoformat(), phone]
            with self._lock:
                self._conn.execute(
                    f"UPDATE readers SET {assignments}, last_seen = ? WHERE phone = ?",
                    values,
                )
                self._conn.commit()
        return self.get_or_create_reader(phone)

    # -- memories --------------------------------------------------------
    def add_memory(self, phone: str, text: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO memories (phone, text, created_at) VALUES (?, ?, ?)",
                (phone, text.strip(), utcnow().isoformat()),
            )
            self._conn.commit()

    def list_memories(self, phone: str, limit: int = 12) -> list[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT text FROM memories WHERE phone = ? ORDER BY id DESC LIMIT ?",
                (phone, limit),
            ).fetchall()
        return [r["text"] for r in reversed(rows)]

    # -- calls -----------------------------------------------------------
    def start_call(self, phone: str, call_sid: str | None) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO calls (call_sid, phone, started_at) VALUES (?, ?, ?)",
                (call_sid, phone, utcnow().isoformat()),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def end_call(self, call_id: int, turns: int, summary: str | None = None) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE calls SET ended_at = ?, turns = ?, summary = ? WHERE id = ?",
                (utcnow().isoformat(), turns, summary, call_id),
            )
            self._conn.commit()

    def call_log(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM calls ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    # -- callbacks -------------------------------------------------------
    def schedule_callback(self, phone: str, minutes: int, topic: str = "") -> str:
        minutes = max(1, min(minutes, 60 * 24))
        due = utcnow() + timedelta(minutes=minutes)
        with self._lock:
            self._conn.execute(
                "INSERT INTO callbacks (phone, due_at, topic, created_at) VALUES (?, ?, ?, ?)",
                (phone, due.isoformat(), topic, utcnow().isoformat()),
            )
            self._conn.commit()
        return due.isoformat()

    def due_callbacks(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM callbacks WHERE status = 'scheduled' AND due_at <= ?",
                (utcnow().isoformat(),),
            ).fetchall()
        return [dict(r) for r in rows]

    def mark_callback(self, callback_id: int, status: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE callbacks SET status = ? WHERE id = ?", (status, callback_id)
            )
            self._conn.commit()

    def pending_callbacks(self, phone: str) -> Iterable[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM callbacks WHERE phone = ? AND status = 'scheduled'",
                (phone,),
            ).fetchall()
        return [dict(r) for r in rows]

    def dump_reader(self, phone: str, total: int = 40) -> dict[str, Any]:
        """Author-facing view of a single reader (handy for the demo overlay)."""
        reader = self.get_or_create_reader(phone)
        position = reader.position(total)
        return {
            "reader": {
                "phone": reader.phone,
                "name": reader.name,
                "progress_chapter": reader.progress_chapter,
                "reading_direction": reader.reading_direction,
                "relationship": reader.relationship,
                "return_calls": reader.return_calls,
            },
            "reading": position.to_dict(),
            "memories": self.list_memories(reader.phone),
            "pending_callbacks": list(self.pending_callbacks(reader.phone)),
        }


def to_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)
