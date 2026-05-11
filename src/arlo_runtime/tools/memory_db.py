"""memory tool — unified memory system backed by SQLite + FTS5.

Pinned memories appear in the system prompt every task.
All memories are searchable on demand via FTS5 with porter stemming.
"""

from __future__ import annotations

import logging
import re
import uuid
from datetime import datetime, timezone
from typing import Any

from ..memory.db import get_memory_db
from ..memory.dedup import dedup_memories, increment_save_counter
from ..memory.scanning import scan_memory_content
from ..telemetry import (
    memory_action as tel_memory_action,
    memory_content_length as tel_memory_content_length,
    memory_corpus_size as tel_memory_corpus_size,
    memory_search_miss as tel_search_miss,
    memory_search_results as tel_search_results,
)
from .registry import HarnessTool, HarnessToolError, ToolContext

logger = logging.getLogger("arlo_runtime")

# Stop words stripped from search queries
_STOP_WORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "shall",
    "should", "may", "might", "must", "can", "could", "am", "to", "of",
    "in", "for", "on", "with", "at", "by", "from", "as", "into", "about",
    "it", "its", "this", "that", "these", "those", "i", "me", "my", "we",
    "our", "you", "your", "he", "him", "his", "she", "her", "they", "them",
    "their", "what", "which", "who", "whom", "and", "but", "or", "not", "no",
    "so", "if", "then", "than", "too", "very", "just",
})

_WORD_RE = re.compile(r"[a-zA-Z0-9]+")


def _build_fts_query(query: str) -> str | None:
    """Build an FTS5 MATCH query from natural language input."""
    words = _WORD_RE.findall(query.lower())
    terms = [w for w in words if w not in _STOP_WORDS]
    if not terms:
        return None
    return " OR ".join(f'"{t}"' for t in terms)


async def _memory_db_run(
    input: dict[str, Any], context: ToolContext
) -> dict[str, Any]:
    action = input.get("action", "")
    conn = get_memory_db(context.config.workspace_dir)

    if action == "save":
        content = input.get("content", "")
        if not content or not content.strip():
            raise HarnessToolError(
                "INVALID_INPUT", "content is required for save action."
            )
        content = content.strip()

        # Content scanning
        violation = scan_memory_content(content)
        if violation:
            raise HarnessToolError("CONTENT_BLOCKED", violation)

        # Exact duplicate rejection. Workspace-agnostic by design: identical
        # text in different workspaces is still noise. The newer save just
        # returns the existing memory_id; caller can explicitly re-tag via
        # delete + re-save if they need a different scope.
        existing = conn.execute(
            "SELECT memory_id FROM memories WHERE content = ? AND status = 'active'",
            (content,),
        ).fetchone()
        if existing:
            return {"status": "already_saved", "memory_id": existing[0]}

        memory_id = uuid.uuid4().hex[:12]
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        pin = 1 if input.get("pin") else 0

        # Scope: default to the active workspace; `global=true` overrides
        # to NULL so the fact applies everywhere with no workspace boost.
        is_global = bool(input.get("global"))
        workspace_id = None if is_global else context.workspace_id

        conn.execute(
            "INSERT INTO memories (memory_id, content, status, source, pinned, workspace_id, created_at, updated_at) "
            "VALUES (?, ?, 'active', 'agent', ?, ?, ?, ?)",
            (memory_id, content, pin, workspace_id, now, now),
        )
        conn.commit()

        # Check dedup threshold
        if increment_save_counter(conn):
            try:
                removed = dedup_memories(context.config.workspace_dir)
                if removed:
                    logger.info("Dedup triggered: removed %d near-duplicate(s)", removed)
            except Exception:
                logger.debug("Dedup failed, continuing", exc_info=True)

        logger.info(
            "memory.save: id=%s pinned=%s workspace_id=%s content=%s",
            memory_id, bool(pin), workspace_id or "global", content[:80],
        )

        tel_memory_action.labels(action="save").inc()
        context.memory_saves_this_turn += 1
        # Content length: watches for omnibus/consolidation behaviour.
        tel_memory_content_length.observe(len(content))
        # Corpus size: refresh the gauge from the source of truth so
        # scrapes always see the current value, even after soft-deletes.
        try:
            active_count = conn.execute(
                "SELECT COUNT(*) FROM memories WHERE status = 'active'"
            ).fetchone()[0]
            tel_memory_corpus_size.set(active_count)
        except Exception:
            pass

        result: dict[str, Any] = {"status": "saved", "memory_id": memory_id}
        if pin:
            result["pinned"] = True
        if workspace_id:
            result["workspace_id"] = workspace_id
        elif is_global:
            result["scope"] = "global"
        return result

    elif action == "search":
        query = input.get("query", "")
        scope = input.get("scope", "all")
        if not query or not query.strip():
            raise HarnessToolError(
                "INVALID_INPUT", "query is required for search action."
            )

        fts_query = _build_fts_query(query)
        if not fts_query:
            return {"results": [], "count": 0, "message": "No searchable terms in query."}

        results: list[dict[str, Any]] = []
        active_workspace_id = context.workspace_id

        # Reciprocal Rank Fusion (RRF) constants
        # k=60 is standard; source weights bias toward curated facts
        _RRF_K = 60
        _SOURCE_WEIGHT = {"fact": 1.0, "conversation": 0.8}
        _PINNED_BONUS = 10.0
        # Soft boost applied when a fact/turn was saved in the caller's
        # active workspace. Base RRF scores are ~0.013–0.016, so +0.01
        # is a gentle nudge — workspace matches surface ahead of
        # similar-relevance non-workspace results, but a highly-relevant
        # global fact still beats a low-relevance workspace fact.
        _WORKSPACE_BONUS = 0.01

        # Search saved facts (memories table) — BM25-ordered
        if scope in ("all", "facts"):
            mem_rows = conn.execute(
                "SELECT m.memory_id, m.content, m.created_at, m.pinned, m.workspace_id "
                "FROM memories_fts fts "
                "JOIN memories m ON fts.rowid = m.rowid "
                "WHERE memories_fts MATCH ? AND m.status = 'active' "
                "ORDER BY bm25(memories_fts) "
                "LIMIT 15",
                (fts_query,),
            ).fetchall()
            for rank, r in enumerate(mem_rows):
                score = (1.0 / (_RRF_K + rank)) * _SOURCE_WEIGHT["fact"]
                if r[3]:  # pinned — absolute bonus, workspace-independent
                    score += _PINNED_BONUS
                if active_workspace_id and r[4] == active_workspace_id:
                    score += _WORKSPACE_BONUS
                results.append({
                    "id": r[0],
                    "source": "fact",
                    "content": r[1],
                    "created_at": r[2],
                    "pinned": bool(r[3]),
                    "workspace_id": r[4],
                    "_score": score,
                })

        # Search past conversations (conversation_turns table) — BM25-ordered
        if scope in ("all", "conversations"):
            try:
                turn_rows = conn.execute(
                    "SELECT ct.turn_id, "
                    "  ct.instruction || '\n---\n' || ct.final_text, "
                    "  ct.created_at, "
                    "  ct.workspace_id "
                    "FROM conversation_turns_fts fts "
                    "JOIN conversation_turns ct ON fts.rowid = ct.rowid "
                    "WHERE conversation_turns_fts MATCH ? AND ct.status = 'active' "
                    "ORDER BY bm25(conversation_turns_fts) "
                    "LIMIT 10",
                    (fts_query,),
                ).fetchall()
                for rank, r in enumerate(turn_rows):
                    score = (1.0 / (_RRF_K + rank)) * _SOURCE_WEIGHT["conversation"]
                    if active_workspace_id and r[3] == active_workspace_id:
                        score += _WORKSPACE_BONUS
                    results.append({
                        "id": r[0],
                        "source": "conversation",
                        "content": r[1],
                        "created_at": r[2],
                        "pinned": False,
                        "workspace_id": r[3],
                        "_score": score,
                    })
            except Exception:
                # Graceful degradation if conversation_turns table doesn't exist yet
                pass

        # Rank by RRF score (relevance), recency as tiebreaker
        results.sort(key=lambda r: (r["_score"], r["created_at"]), reverse=True)
        results = results[:20]
        for r in results:
            del r["_score"]

        logger.info(
            "memory.search: query=%s scope=%s results=%d",
            query.strip()[:60], scope, len(results),
        )

        tel_memory_action.labels(action="search").inc()
        tel_search_results.observe(len(results))

        if not results:
            tel_search_miss.inc()
            return {"results": [], "count": 0, "message": "No results found."}

        # Format as readable markdown with source tags
        lines = [f"Found {len(results)} result(s):\n"]
        for r in results:
            tag = f"[{r['source']}"
            if r.get("pinned"):
                tag += ", pinned"
            tag += "]"
            content_preview = r["content"][:200]
            if len(r["content"]) > 200:
                content_preview += "..."
            lines.append(f"- [{r['id']}] {tag} {content_preview}")

        return {
            "results": results,
            "count": len(results),
            "formatted": "\n".join(lines),
        }

    elif action == "update":
        memory_id = input.get("memory_id", "")
        content = input.get("content", "")
        if not memory_id or not memory_id.strip():
            raise HarnessToolError(
                "INVALID_INPUT", "memory_id is required for update action."
            )
        if not content or not content.strip():
            raise HarnessToolError(
                "INVALID_INPUT", "content is required for update action."
            )
        memory_id = memory_id.strip()
        content = content.strip()

        violation = scan_memory_content(content)
        if violation:
            raise HarnessToolError("CONTENT_BLOCKED", violation)

        row = conn.execute(
            "SELECT status FROM memories WHERE memory_id = ?", (memory_id,)
        ).fetchone()
        if not row or row[0] != "active":
            raise HarnessToolError(
                "NOT_FOUND", f"Memory {memory_id} not found."
            )

        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        conn.execute(
            "UPDATE memories SET content = ?, updated_at = ? WHERE memory_id = ?",
            (content, now, memory_id),
        )
        conn.commit()

        logger.info("memory.update: id=%s content=%s", memory_id, content[:80])
        tel_memory_action.labels(action="update").inc()
        return {"status": "updated", "memory_id": memory_id}

    elif action == "pin":
        memory_id = input.get("memory_id", "")
        if not memory_id or not memory_id.strip():
            raise HarnessToolError(
                "INVALID_INPUT", "memory_id is required for pin action."
            )
        memory_id = memory_id.strip()

        row = conn.execute(
            "SELECT status, pinned FROM memories WHERE memory_id = ?", (memory_id,)
        ).fetchone()
        if not row or row[0] != "active":
            raise HarnessToolError(
                "NOT_FOUND", f"Memory {memory_id} not found."
            )
        if row[1]:
            return {"status": "already_pinned", "memory_id": memory_id}

        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        conn.execute(
            "UPDATE memories SET pinned = 1, updated_at = ? WHERE memory_id = ?",
            (now, memory_id),
        )
        conn.commit()

        logger.info("memory.pin: id=%s", memory_id)
        tel_memory_action.labels(action="pin").inc()
        return {"status": "pinned", "memory_id": memory_id}

    elif action == "unpin":
        memory_id = input.get("memory_id", "")
        if not memory_id or not memory_id.strip():
            raise HarnessToolError(
                "INVALID_INPUT", "memory_id is required for unpin action."
            )
        memory_id = memory_id.strip()

        row = conn.execute(
            "SELECT status, pinned FROM memories WHERE memory_id = ?", (memory_id,)
        ).fetchone()
        if not row or row[0] != "active":
            raise HarnessToolError(
                "NOT_FOUND", f"Memory {memory_id} not found."
            )
        if not row[1]:
            return {"status": "not_pinned", "memory_id": memory_id}

        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        conn.execute(
            "UPDATE memories SET pinned = 0, updated_at = ? WHERE memory_id = ?",
            (now, memory_id),
        )
        conn.commit()

        logger.info("memory.unpin: id=%s", memory_id)
        tel_memory_action.labels(action="unpin").inc()
        return {"status": "unpinned", "memory_id": memory_id}

    elif action == "delete":
        memory_id = input.get("memory_id", "")
        if not memory_id or not memory_id.strip():
            raise HarnessToolError(
                "INVALID_INPUT", "memory_id is required for delete action."
            )
        memory_id = memory_id.strip()

        row = conn.execute(
            "SELECT status FROM memories WHERE memory_id = ?", (memory_id,)
        ).fetchone()
        if not row:
            raise HarnessToolError(
                "NOT_FOUND", f"Memory {memory_id} not found."
            )
        if row[0] == "expired":
            return {"status": "already_deleted", "memory_id": memory_id}

        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        conn.execute(
            "UPDATE memories SET status = 'expired', updated_at = ? WHERE memory_id = ?",
            (now, memory_id),
        )
        conn.commit()

        return {"status": "deleted", "memory_id": memory_id}

    else:
        raise HarnessToolError("INVALID_INPUT", f'Unknown action "{action}".')


memory_db_tool = HarnessTool(
    id="memory",
    description=(
        "Your memory system. Pinned memories appear in your prompt every task. "
        "All memories are searchable on demand.\n\n"
        "IMPORTANT: When the user asks about something not in your pinned memory, "
        "SEARCH before saying you don't know.\n\n"
        "SAVE ONE FACT PER CALL. \"Cal worked at Oracle\" is one fact; \"Cal "
        "worked at Oracle, Datadog, and HashiCorp\" is three — call save three "
        "times, not once. Atomic saves dedupe, update, and compose correctly. "
        "Omnibus records can't be split later.\n\n"
        "Actions:\n"
        "- save: Store a fact. Use pin=true for key facts you need every task. "
        "Saves auto-tag with the active workspace so they rank higher there on "
        "future searches; set global=true for facts that apply everywhere (user "
        "identity, timezone, long-term preferences).\n"
        "- search: Find memories and past conversations by keyword (stemming: 'deploy' matches 'deploying'). "
        "Results from the active workspace rank higher, but everything stays searchable.\n"
        "  Use scope='facts' for saved facts only, scope='conversations' for past tasks only.\n"
        "- update: Correct a fact in place by memory_id.\n"
        "- pin: Add a memory to your pinned context.\n"
        "- unpin: Remove from pinned context (stays searchable).\n"
        "- delete: Soft-delete a memory.\n\n"
        "Tips:\n"
        "- Pin sparingly — only things you need every task.\n"
        "- Save proactively when you learn something worth recalling.\n"
        "- Don't save temporary task details.\n"
        "- Prefer global=true for cross-workspace facts (who the user is, how they "
        "communicate). Leave default for topic/project-scoped facts."
    ),
    parameters={
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["save", "search", "update", "pin", "unpin", "delete"],
                "description": (
                    "save = store content. search = find by keyword. "
                    "update = correct in place. pin/unpin = manage prompt context. "
                    "delete = soft-delete."
                ),
            },
            "content": {
                "type": "string",
                "description": "Content (for save and update actions).",
            },
            "query": {
                "type": "string",
                "description": "Search query (for search action).",
            },
            "memory_id": {
                "type": "string",
                "description": "Memory ID (for update, pin, unpin, delete actions).",
            },
            "pin": {
                "type": "boolean",
                "description": "Pin to prompt on save (default false).",
            },
            "global": {
                "type": "boolean",
                "description": (
                    "On save: mark this fact as global (applies across all "
                    "workspaces). Default false — facts auto-tag with the active "
                    "workspace. Use for cross-cutting facts like user identity."
                ),
            },
            "scope": {
                "type": "string",
                "enum": ["all", "facts", "conversations"],
                "description": "Search scope: all (default), facts only, or conversations only.",
            },
        },
        "required": ["action"],
    },
    run=_memory_db_run,
)
