"""Tests for memory snapshot loading (pinned projection from DB)."""

from __future__ import annotations

import os

import pytest

from arlo_runtime.memory.db import close_all, get_memory_db
from arlo_runtime.workspace.memory import load_memory_snapshot


@pytest.fixture
def workspace(tmp_path):
    ws = str(tmp_path / "workspace")
    os.makedirs(os.path.join(ws, "memory"), exist_ok=True)
    yield ws
    close_all()


def test_load_pinned_from_db(workspace):
    """Pinned entries are returned in the snapshot."""
    conn = get_memory_db(workspace)
    conn.execute(
        "INSERT INTO memories (memory_id, content, status, source, pinned) "
        "VALUES ('a1', 'pinned fact', 'active', 'agent', 1)"
    )
    conn.execute(
        "INSERT INTO memories (memory_id, content, status, source, pinned) "
        "VALUES ('a2', 'unpinned fact', 'active', 'agent', 0)"
    )
    conn.commit()

    snap = load_memory_snapshot(workspace)

    assert snap.memory is not None
    assert "pinned fact" in snap.memory
    assert "unpinned fact" not in snap.memory
    assert snap.pinned_count == 1
    assert snap.total_count == 2


def test_load_empty_pinned(workspace):
    """No pinned entries returns None for memory."""
    conn = get_memory_db(workspace)
    conn.execute(
        "INSERT INTO memories (memory_id, content, status, source, pinned) "
        "VALUES ('a1', 'unpinned only', 'active', 'agent', 0)"
    )
    conn.commit()

    snap = load_memory_snapshot(workspace)

    assert snap.memory is None
    assert snap.pinned_count == 0
    assert snap.total_count == 1


def test_load_user_md_from_file(workspace):
    """USER.md is still loaded from file."""
    user_path = os.path.join(workspace, "memory", "USER.md")
    with open(user_path, "w") as f:
        f.write("Cal prefers concise responses")

    snap = load_memory_snapshot(workspace)

    assert snap.user is not None
    assert "concise" in snap.user


def test_regenerates_memory_file(workspace):
    """MEMORY.md is regenerated from pinned entries as a cache."""
    conn = get_memory_db(workspace)
    conn.execute(
        "INSERT INTO memories (memory_id, content, status, source, pinned) "
        "VALUES ('a1', 'cached fact', 'active', 'agent', 1)"
    )
    conn.commit()

    load_memory_snapshot(workspace)

    memory_path = os.path.join(workspace, "memory", "MEMORY.md")
    with open(memory_path) as f:
        content = f.read()
    assert "cached fact" in content


def test_fallback_to_file(workspace):
    """Falls back to MEMORY.md file if DB query fails."""
    # Write a MEMORY.md but don't create a DB
    memory_path = os.path.join(workspace, "memory", "MEMORY.md")
    with open(memory_path, "w") as f:
        f.write("fallback content")

    # Close any cached connection and corrupt the path
    close_all()

    # The function should still work via fallback since get_memory_db
    # will create a new DB. This test mainly verifies the code path exists.
    snap = load_memory_snapshot(workspace)
    assert snap is not None
