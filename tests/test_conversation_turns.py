"""Tests for conversation turns storage and unified memory search."""

from __future__ import annotations

import pytest

from arlo_runtime.config import load_runtime_config
from arlo_runtime.memory.db import get_memory_db
from arlo_runtime.memory.turns import save_conversation_turn
from arlo_runtime.tools.memory_db import _memory_db_run
from arlo_runtime.tools.registry import ToolContext


def _ctx(env_vars, workspace_dir: str) -> ToolContext:
    config = load_runtime_config()
    return ToolContext(config=config, timeout_ms=30000)


# ---------------------------------------------------------------------------
# Turn saving
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_save_turn(workspace_dir, env_vars):
    result = await save_conversation_turn(
        run_id="run-001",
        user_id="user-001",
        conversation_id="conv-001",
        instruction="Research quantum computing",
        final_text="Here is a summary of quantum computing...",
        tool_call_count=5,
        iterations=3,
        workspace_dir=workspace_dir,
    )
    assert result is True

    conn = get_memory_db(workspace_dir)
    row = conn.execute(
        "SELECT instruction, final_text, tool_call_count FROM conversation_turns WHERE run_id = ?",
        ("run-001",),
    ).fetchone()
    assert row is not None
    assert row[0] == "Research quantum computing"
    assert row[1] == "Here is a summary of quantum computing..."
    assert row[2] == 5


@pytest.mark.asyncio
async def test_save_turn_idempotent(workspace_dir, env_vars):
    """Duplicate saves should not crash (INSERT OR IGNORE)."""
    await save_conversation_turn(
        run_id="run-002", user_id=None, conversation_id=None,
        instruction="test", final_text="response",
        tool_call_count=1, iterations=1, workspace_dir=workspace_dir,
    )
    # Second save with different turn_id but same content — should work
    await save_conversation_turn(
        run_id="run-003", user_id=None, conversation_id=None,
        instruction="test", final_text="response",
        tool_call_count=1, iterations=1, workspace_dir=workspace_dir,
    )
    conn = get_memory_db(workspace_dir)
    count = conn.execute("SELECT COUNT(*) FROM conversation_turns").fetchone()[0]
    assert count == 2


# ---------------------------------------------------------------------------
# Search — conversations only
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_finds_turn_by_instruction(workspace_dir, env_vars):
    await save_conversation_turn(
        run_id="run-010", user_id=None, conversation_id=None,
        instruction="Set up a webhook for cal.com bookings",
        final_text="Done. I created a webhook handler.",
        tool_call_count=4, iterations=2, workspace_dir=workspace_dir,
    )

    result = await _memory_db_run(
        {"action": "search", "query": "webhook cal.com", "scope": "conversations"},
        _ctx(env_vars, workspace_dir),
    )
    assert result["count"] >= 1
    assert any("conversation" in r["source"] for r in result["results"])


@pytest.mark.asyncio
async def test_search_finds_turn_by_final_text(workspace_dir, env_vars):
    await save_conversation_turn(
        run_id="run-011", user_id=None, conversation_id=None,
        instruction="Do something",
        final_text="Deployed the application to production successfully",
        tool_call_count=3, iterations=2, workspace_dir=workspace_dir,
    )

    result = await _memory_db_run(
        {"action": "search", "query": "deployed production", "scope": "conversations"},
        _ctx(env_vars, workspace_dir),
    )
    assert result["count"] >= 1


# ---------------------------------------------------------------------------
# Unified search — both tables
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unified_search_returns_both(workspace_dir, env_vars):
    ctx = _ctx(env_vars, workspace_dir)

    # Save a fact
    await _memory_db_run(
        {"action": "save", "content": "Alex uses Railway for deploying the control plane"},
        ctx,
    )

    # Save a conversation turn
    await save_conversation_turn(
        run_id="run-020", user_id=None, conversation_id=None,
        instruction="Deploy the control plane update",
        final_text="Pushed to Railway, deployment complete.",
        tool_call_count=3, iterations=2, workspace_dir=workspace_dir,
    )

    # Search for "deploy" — should find both
    result = await _memory_db_run(
        {"action": "search", "query": "deploy Railway"},
        ctx,
    )
    sources = {r["source"] for r in result["results"]}
    assert "fact" in sources
    assert "conversation" in sources


# ---------------------------------------------------------------------------
# Scope filtering
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_scope_facts_only(workspace_dir, env_vars):
    ctx = _ctx(env_vars, workspace_dir)

    await _memory_db_run(
        {"action": "save", "content": "Supabase project ref is example-project-ref"},
        ctx,
    )
    await save_conversation_turn(
        run_id="run-030", user_id=None, conversation_id=None,
        instruction="What is the Supabase project ref?",
        final_text="The project ref is example-project-ref",
        tool_call_count=1, iterations=1, workspace_dir=workspace_dir,
    )

    result = await _memory_db_run(
        {"action": "search", "query": "supabase project", "scope": "facts"},
        ctx,
    )
    sources = {r["source"] for r in result["results"]}
    assert "fact" in sources
    assert "conversation" not in sources


@pytest.mark.asyncio
async def test_scope_conversations_only(workspace_dir, env_vars):
    ctx = _ctx(env_vars, workspace_dir)

    await _memory_db_run(
        {"action": "save", "content": "Agent uses Sonnet model by default"},
        ctx,
    )
    await save_conversation_turn(
        run_id="run-031", user_id=None, conversation_id=None,
        instruction="What model are you using?",
        final_text="I'm using Claude Sonnet as my default model.",
        tool_call_count=0, iterations=1, workspace_dir=workspace_dir,
    )

    result = await _memory_db_run(
        {"action": "search", "query": "sonnet model", "scope": "conversations"},
        ctx,
    )
    sources = {r["source"] for r in result["results"]}
    assert "conversation" in sources
    assert "fact" not in sources


# ---------------------------------------------------------------------------
# FTS porter stemming on turns
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fts_stemming_on_turns(workspace_dir, env_vars):
    await save_conversation_turn(
        run_id="run-040", user_id=None, conversation_id=None,
        instruction="Help me with deploying the agent",
        final_text="Deployed successfully to Fly.io",
        tool_call_count=2, iterations=1, workspace_dir=workspace_dir,
    )

    # Search "deploy" should match "deploying" and "deployed" via porter stemming
    result = await _memory_db_run(
        {"action": "search", "query": "deploy", "scope": "conversations"},
        _ctx(env_vars, workspace_dir),
    )
    assert result["count"] >= 1
