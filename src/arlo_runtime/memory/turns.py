"""Conversation turn persistence — save turns to local SQLite for search.

Forward-only capture: each user_message task saves its instruction + response.
Searchable via FTS5 through the unified memory search.
Best-effort, fire-and-forget, never blocks the caller.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone

from .db import get_memory_db

logger = logging.getLogger("arlo_runtime")


async def save_conversation_turn(
    run_id: str,
    user_id: str | None,
    conversation_id: str | None,
    instruction: str,
    final_text: str,
    tool_call_count: int,
    iterations: int,
    workspace_dir: str,
    workspace_id: str | None = None,
) -> bool:
    """Save a conversation turn to local SQLite. Best-effort, never raises.

    `workspace_id` is persisted so later searches in the same workspace can
    apply a soft ranking boost. NULL (the default) means the turn has no
    workspace context — still searchable, just not boosted anywhere.
    """
    try:
        conn = get_memory_db(workspace_dir)
        turn_id = uuid.uuid4().hex[:12]
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

        conn.execute(
            "INSERT OR IGNORE INTO conversation_turns "
            "(turn_id, run_id, user_id, conversation_id, instruction, final_text, "
            " tool_call_count, iterations, status, workspace_id, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)",
            (
                turn_id,
                run_id,
                user_id,
                conversation_id,
                instruction,
                final_text,
                tool_call_count,
                iterations,
                workspace_id,
                now,
            ),
        )
        conn.commit()
        logger.info("turn.saved run_id=%s turn_id=%s workspace_id=%s", run_id, turn_id, workspace_id or "-")
        return True
    except Exception:
        logger.warning("turn.save_failed", exc_info=True)
        return False
