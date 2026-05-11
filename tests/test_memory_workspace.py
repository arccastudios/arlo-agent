"""Tests for workspace-scoped memory (Phase 3).

Covers:
- Save auto-tags with active workspace_id from ToolContext
- `global=true` override persists NULL
- Missing workspace context saves NULL gracefully (no crash)
- Search applies +0.01 boost only to workspace-matching rows
- Workspace boost does NOT override the pinned +10.0 bonus
- Dedup is workspace-agnostic (content-only)
- Conversation turns tag with workspace_id at save time
"""

from __future__ import annotations

import pytest

from arlo_runtime.config import load_runtime_config
from arlo_runtime.memory.db import get_memory_db
from arlo_runtime.memory.turns import save_conversation_turn
from arlo_runtime.tools.memory_db import _memory_db_run
from arlo_runtime.tools.registry import ToolContext


def _ctx(workspace_dir: str, workspace_id: str | None = None) -> ToolContext:
    """Build a ToolContext with optional workspace scope."""
    config = load_runtime_config()
    return ToolContext(
        config=config,
        timeout_ms=30000,
        workspace_id=workspace_id,
    )


# ---------------------------------------------------------------------------
# Save: tagging paths
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_save_auto_tags_active_workspace(workspace_dir, env_vars):
    ctx = _ctx(workspace_dir, workspace_id="ws-finance")
    result = await _memory_db_run(
        {"action": "save", "content": "user prefers bond allocation over equities"},
        ctx,
    )
    assert result["status"] == "saved"
    assert result["workspace_id"] == "ws-finance"

    conn = get_memory_db(workspace_dir)
    row = conn.execute(
        "SELECT workspace_id FROM memories WHERE memory_id = ?",
        (result["memory_id"],),
    ).fetchone()
    assert row[0] == "ws-finance"


@pytest.mark.asyncio
async def test_save_global_overrides_to_null(workspace_dir, env_vars):
    ctx = _ctx(workspace_dir, workspace_id="ws-finance")
    result = await _memory_db_run(
        {
            "action": "save",
            "content": "user's name is Alex",
            "global": True,
        },
        ctx,
    )
    assert result["status"] == "saved"
    assert "workspace_id" not in result
    assert result.get("scope") == "global"

    conn = get_memory_db(workspace_dir)
    row = conn.execute(
        "SELECT workspace_id FROM memories WHERE memory_id = ?",
        (result["memory_id"],),
    ).fetchone()
    assert row[0] is None


@pytest.mark.asyncio
async def test_save_without_workspace_context_stores_null(workspace_dir, env_vars):
    """When ToolContext has no workspace_id, save persists NULL (global)."""
    ctx = _ctx(workspace_dir, workspace_id=None)
    result = await _memory_db_run(
        {"action": "save", "content": "this fact has no workspace context"},
        ctx,
    )
    assert result["status"] == "saved"
    assert "workspace_id" not in result

    conn = get_memory_db(workspace_dir)
    row = conn.execute(
        "SELECT workspace_id FROM memories WHERE memory_id = ?",
        (result["memory_id"],),
    ).fetchone()
    assert row[0] is None


# ---------------------------------------------------------------------------
# Search: workspace boost
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_boosts_workspace_matching_facts(workspace_dir, env_vars):
    # Save the same-topic fact in two workspaces + one global
    in_ws = _ctx(workspace_dir, workspace_id="ws-finance")
    other_ws = _ctx(workspace_dir, workspace_id="ws-cooking")
    global_ctx = _ctx(workspace_dir, workspace_id=None)

    await _memory_db_run(
        {"action": "save", "content": "finance research about treasuries bond yields"},
        in_ws,
    )
    await _memory_db_run(
        {"action": "save", "content": "cooking research about pasta dough yields"},
        other_ws,
    )
    await _memory_db_run(
        {"action": "save", "content": "global research about yields in supply chains"},
        global_ctx,
    )

    # Searching from ws-finance should rank the finance fact first.
    finance_search = await _memory_db_run(
        {"action": "search", "query": "research yields"},
        in_ws,
    )
    assert finance_search["count"] >= 1
    first = finance_search["results"][0]
    assert first["workspace_id"] == "ws-finance"


@pytest.mark.asyncio
async def test_search_without_active_workspace_applies_no_boost(workspace_dir, env_vars):
    """With no active workspace, all facts compete on pure BM25/pin score."""
    finance_ctx = _ctx(workspace_dir, workspace_id="ws-finance")
    await _memory_db_run(
        {"action": "save", "content": "finance research about treasuries bond yields"},
        finance_ctx,
    )
    await _memory_db_run(
        {"action": "save", "content": "global research about yields in supply chains"},
        _ctx(workspace_dir, workspace_id=None),
    )

    no_ws = _ctx(workspace_dir, workspace_id=None)
    result = await _memory_db_run(
        {"action": "search", "query": "research yields"},
        no_ws,
    )
    # Both should surface, ordering by BM25 alone — no crash, no boost.
    assert result["count"] >= 2


@pytest.mark.asyncio
async def test_pinned_bonus_beats_workspace_boost(workspace_dir, env_vars):
    """A pinned global fact should outrank a non-pinned workspace-matching fact."""
    finance_ctx = _ctx(workspace_dir, workspace_id="ws-finance")

    # Global pinned fact (higher-priority base)
    await _memory_db_run(
        {
            "action": "save",
            "content": "global pinned reminder about bond ladder strategies",
            "pin": True,
            "global": True,
        },
        _ctx(workspace_dir, workspace_id=None),
    )
    # Workspace-scoped non-pinned fact (would otherwise get the boost)
    await _memory_db_run(
        {"action": "save", "content": "finance quick note about bond purchases today"},
        finance_ctx,
    )

    result = await _memory_db_run(
        {"action": "search", "query": "bond"},
        finance_ctx,
    )
    assert result["count"] >= 2
    first = result["results"][0]
    # The pinned fact wins on the +10 bonus even though the other fact is
    # workspace-matched.
    assert first["pinned"] is True


# ---------------------------------------------------------------------------
# Dedup: workspace-agnostic
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dedup_is_workspace_agnostic(workspace_dir, env_vars):
    """Identical content across workspaces is treated as duplicate (newer wins)."""
    first = await _memory_db_run(
        {"action": "save", "content": "identical fact text here"},
        _ctx(workspace_dir, workspace_id="ws-a"),
    )
    assert first["status"] == "saved"

    second = await _memory_db_run(
        {"action": "save", "content": "identical fact text here"},
        _ctx(workspace_dir, workspace_id="ws-b"),
    )
    # Second call returns the existing memory_id — no new row.
    assert second["status"] == "already_saved"
    assert second["memory_id"] == first["memory_id"]


# ---------------------------------------------------------------------------
# Conversation turns
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_conversation_turn_tagged_with_workspace(workspace_dir, env_vars):
    await save_conversation_turn(
        run_id="run-ws-001",
        user_id="u",
        conversation_id="c",
        instruction="ping",
        final_text="pong",
        tool_call_count=0,
        iterations=1,
        workspace_dir=workspace_dir,
        workspace_id="ws-finance",
    )
    conn = get_memory_db(workspace_dir)
    row = conn.execute(
        "SELECT workspace_id FROM conversation_turns WHERE run_id = ?",
        ("run-ws-001",),
    ).fetchone()
    assert row[0] == "ws-finance"


@pytest.mark.asyncio
async def test_conversation_turn_without_workspace_is_null(workspace_dir, env_vars):
    await save_conversation_turn(
        run_id="run-ws-002",
        user_id="u",
        conversation_id="c",
        instruction="ping",
        final_text="pong",
        tool_call_count=0,
        iterations=1,
        workspace_dir=workspace_dir,
    )
    conn = get_memory_db(workspace_dir)
    row = conn.execute(
        "SELECT workspace_id FROM conversation_turns WHERE run_id = ?",
        ("run-ws-002",),
    ).fetchone()
    assert row[0] is None
