"""Tests for memory deduplication."""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone

import pytest

from arlo_runtime.memory.db import close_all, get_memory_db
from arlo_runtime.memory.dedup import (
    _similarity,
    _word_set,
    dedup_memories,
    increment_save_counter,
)


@pytest.fixture
def workspace(tmp_path):
    ws = str(tmp_path / "workspace")
    os.makedirs(os.path.join(ws, "memory"), exist_ok=True)
    yield ws
    close_all()


def _insert(conn, content, source="agent", pinned=0, created_at=None):
    mid = uuid.uuid4().hex[:12]
    now = created_at or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    conn.execute(
        "INSERT INTO memories (memory_id, content, status, source, pinned, created_at, updated_at) "
        "VALUES (?, ?, 'active', ?, ?, ?, ?)",
        (mid, content, source, pinned, now, now),
    )
    conn.commit()
    return mid


# --- similarity ---


def test_word_set():
    words = _word_set("Alex uses Postgres for the database")
    assert "alex" in words
    assert "supabase" in words
    assert "the" in words  # word_set doesn't strip stop words


def test_similarity_identical():
    a = _word_set("Alex uses Postgres")
    assert _similarity(a, a) == 1.0


def test_similarity_different():
    a = _word_set("Alex uses Postgres")
    b = _word_set("Deploy target is Fly")
    assert _similarity(a, b) < 0.3


def test_similarity_high_overlap():
    a = _word_set("Alex uses Postgres for the database")
    b = _word_set("Alex uses Postgres for database storage")
    assert _similarity(a, b) >= 0.7


def test_similarity_empty():
    assert _similarity(set(), {"word"}) == 0.0


# --- dedup_memories ---


def test_exact_duplicates_removed(workspace):
    conn = get_memory_db(workspace)
    _insert(conn, "Alex uses Postgres", created_at="2026-03-01 00:00:00")
    _insert(conn, "Alex uses Postgres", created_at="2026-03-02 00:00:00")

    removed = dedup_memories(workspace)
    assert removed == 1

    active = conn.execute(
        "SELECT COUNT(*) FROM memories WHERE status = 'active'"
    ).fetchone()[0]
    assert active == 1

    # The newer one survives
    survivor = conn.execute(
        "SELECT created_at FROM memories WHERE status = 'active'"
    ).fetchone()[0]
    assert "2026-03-02" in survivor


def test_near_duplicates_removed(workspace):
    conn = get_memory_db(workspace)
    _insert(conn, "Alex uses Postgres for the database", created_at="2026-03-01 00:00:00")
    _insert(conn, "Alex uses Postgres for database storage", created_at="2026-03-02 00:00:00")

    removed = dedup_memories(workspace)
    assert removed == 1


def test_keeps_newest(workspace):
    conn = get_memory_db(workspace)
    old_id = _insert(conn, "deploy target is Fly.io", created_at="2026-03-01 00:00:00")
    new_id = _insert(conn, "deploy target is Fly.io for agent", created_at="2026-03-02 00:00:00")

    dedup_memories(workspace)

    old_status = conn.execute(
        "SELECT status FROM memories WHERE memory_id = ?", (old_id,)
    ).fetchone()[0]
    new_status = conn.execute(
        "SELECT status FROM memories WHERE memory_id = ?", (new_id,)
    ).fetchone()[0]

    assert new_status == "active"
    assert old_status == "expired"


def test_skips_migration_source(workspace):
    conn = get_memory_db(workspace)
    _insert(conn, "migrated fact about deployment", source="migration")
    _insert(conn, "migrated fact about deployment process", source="migration")

    removed = dedup_memories(workspace)
    assert removed == 0


def test_skips_pinned(workspace):
    conn = get_memory_db(workspace)
    _insert(conn, "pinned important fact", pinned=1)
    _insert(conn, "pinned important fact duplicate", pinned=0)

    # The pinned entry is excluded from dedup candidates,
    # but the unpinned one with only 1 entry won't form a group
    removed = dedup_memories(workspace)
    assert removed == 0

    # Both should still be active
    active = conn.execute(
        "SELECT COUNT(*) FROM memories WHERE status = 'active'"
    ).fetchone()[0]
    assert active == 2


def test_different_content_not_deduped(workspace):
    conn = get_memory_db(workspace)
    _insert(conn, "Alex prefers dark mode")
    _insert(conn, "Deploy target is Fly.io")
    _insert(conn, "Supabase project ref is example-project-ref")

    removed = dedup_memories(workspace)
    assert removed == 0


def test_single_entry_no_dedup(workspace):
    conn = get_memory_db(workspace)
    _insert(conn, "only one entry")

    removed = dedup_memories(workspace)
    assert removed == 0


# --- increment_save_counter ---


def test_counter_increments(workspace):
    conn = get_memory_db(workspace)

    for i in range(49):
        assert increment_save_counter(conn) is False

    assert increment_save_counter(conn) is True


def test_counter_resets_after_threshold(workspace):
    conn = get_memory_db(workspace)

    # Hit threshold
    for _ in range(50):
        increment_save_counter(conn)

    # Counter should be reset
    row = conn.execute(
        "SELECT value FROM meta WHERE key = 'saves_since_dedup'"
    ).fetchone()
    assert row[0] == "0"

    # Next 49 should be False
    assert increment_save_counter(conn) is False
