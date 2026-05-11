"""SQLite connection management and schema for searchable memory."""

from __future__ import annotations

import logging
import os
import sqlite3
import threading

logger = logging.getLogger("arlo_runtime")

_CURRENT_SCHEMA_VERSION = 4

_V1_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);

CREATE TABLE IF NOT EXISTS memories (
    memory_id TEXT PRIMARY KEY,
    content TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    source TEXT NOT NULL DEFAULT 'agent',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    content, content=memories, content_rowid=rowid, tokenize='porter'
);

-- Auto-sync FTS on all base table changes
CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, content) VALUES (new.rowid, new.content);
END;

CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content) VALUES('delete', old.rowid, old.content);
END;

CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content) VALUES('delete', old.rowid, old.content);
    INSERT INTO memories_fts(rowid, content) VALUES (new.rowid, new.content);
END;
"""

_V3_MIGRATION = """
CREATE TABLE IF NOT EXISTS conversation_turns (
    turn_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    user_id TEXT,
    conversation_id TEXT,
    instruction TEXT NOT NULL,
    final_text TEXT NOT NULL,
    tool_call_count INTEGER DEFAULT 0,
    iterations INTEGER DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'active',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE VIRTUAL TABLE IF NOT EXISTS conversation_turns_fts USING fts5(
    searchable_text,
    content=conversation_turns,
    content_rowid=rowid,
    tokenize='porter'
);

CREATE TRIGGER IF NOT EXISTS conversation_turns_ai AFTER INSERT ON conversation_turns BEGIN
    INSERT INTO conversation_turns_fts(rowid, searchable_text)
    VALUES (new.rowid, new.instruction || ' ' || new.final_text);
END;

CREATE TRIGGER IF NOT EXISTS conversation_turns_ad AFTER DELETE ON conversation_turns BEGIN
    INSERT INTO conversation_turns_fts(conversation_turns_fts, rowid, searchable_text)
    VALUES ('delete', old.rowid, old.instruction || ' ' || old.final_text);
END;

CREATE TRIGGER IF NOT EXISTS conversation_turns_au AFTER UPDATE ON conversation_turns BEGIN
    INSERT INTO conversation_turns_fts(conversation_turns_fts, rowid, searchable_text)
    VALUES ('delete', old.rowid, old.instruction || ' ' || old.final_text);
    INSERT INTO conversation_turns_fts(rowid, searchable_text)
    VALUES (new.rowid, new.instruction || ' ' || new.final_text);
END;
"""

# Module-level cache: workspace_dir -> connection
_connections: dict[str, sqlite3.Connection] = {}
_lock = threading.Lock()


def get_memory_db(workspace_dir: str) -> sqlite3.Connection:
    """Get or create a cached SQLite connection for the workspace."""
    with _lock:
        if workspace_dir in _connections:
            return _connections[workspace_dir]

        db_path = os.path.join(workspace_dir, "memory", "arlo.db")
        os.makedirs(os.path.dirname(db_path), exist_ok=True)

        conn = sqlite3.connect(db_path, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")

        # Check schema version and apply migrations
        _ensure_schema(conn)

        _connections[workspace_dir] = conn
        logger.info("Memory DB ready at %s", db_path)
        return conn


def _ensure_schema(conn: sqlite3.Connection) -> None:
    """Apply schema migrations based on version tracking."""
    # Check if meta table exists
    cursor = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='meta'"
    )
    has_meta = cursor.fetchone() is not None

    current_version = 0
    if has_meta:
        row = conn.execute(
            "SELECT value FROM meta WHERE key='schema_version'"
        ).fetchone()
        if row:
            current_version = int(row[0])

    if current_version < 1:
        conn.executescript(_V1_SCHEMA)
        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_version', '1')",
        )
        conn.commit()
        logger.info("Memory DB schema v1 applied")
        current_version = 1

    if current_version < 2:
        conn.execute("ALTER TABLE memories ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0")
        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_version', '2')",
        )
        conn.commit()
        logger.info("Memory DB schema v2 applied (pinned column)")
        current_version = 2

    if current_version < 3:
        conn.executescript(_V3_MIGRATION)
        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_version', '3')",
        )
        conn.commit()
        logger.info("Memory DB schema v3 applied (conversation_turns table)")
        current_version = 3

    if current_version < 4:
        # Workspace-scoped memory: soft retrieval boost for facts saved in
        # the active workspace. NULL means "global" (applies everywhere).
        # Existing rows become NULL — purely additive.
        conn.execute("ALTER TABLE memories ADD COLUMN workspace_id TEXT")
        conn.execute("ALTER TABLE conversation_turns ADD COLUMN workspace_id TEXT")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memories_workspace ON memories(workspace_id) WHERE workspace_id IS NOT NULL"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_conversation_turns_workspace ON conversation_turns(workspace_id) WHERE workspace_id IS NOT NULL"
        )
        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_version', '4')",
        )
        conn.commit()
        logger.info("Memory DB schema v4 applied (workspace_id column on memories + conversation_turns)")


def close_all() -> None:
    """Close all cached connections. Used in tests."""
    with _lock:
        for conn in _connections.values():
            try:
                conn.close()
            except Exception:
                pass
        _connections.clear()
