"""Fact extraction from conversation segments.

Calls Haiku to extract durable knowledge before messages are discarded
during context compression. Best-effort — never blocks the caller.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any

from .providers import TokenUsage, call_anthropic, call_openai, is_openai_compat

from ..memory.db import get_memory_db
from ..memory.scanning import scan_memory_content

logger = logging.getLogger("arlo_runtime")


def _parse_llm_json(raw: str) -> Any | None:
    """Extract and parse a JSON object from LLM output.

    Tries three strategies in order:
    1. Direct parse — handles well-behaved responses.
    2. Strip markdown code fences — handles ```json ... ``` wrapping.
    3. First-brace to last-brace — handles models that emit reasoning prose
       before the actual JSON object (the "prose-prefix" pattern).

    Returns the parsed Python object, or None if all strategies fail.
    """
    text = raw.strip()

    # Strategy 1: direct parse
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        pass

    # Strategy 2: strip markdown code fences
    if "```" in text:
        lines = text.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        stripped = "\n".join(lines).strip()
        try:
            return json.loads(stripped)
        except (json.JSONDecodeError, ValueError):
            pass
    else:
        stripped = text

    # Strategy 3: extract first {...} ... last } substring
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(stripped[start : end + 1])
        except (json.JSONDecodeError, ValueError):
            pass

    return None

DEFAULT_AUX_MODEL = "claude-haiku-4-5-20251001"

EXTRACTION_PROMPT = (
    "Review the following conversation segment. Extract any durable knowledge "
    "worth remembering long-term:\n"
    "- User preferences, facts about the user, or personal context\n"
    "- Project decisions, architecture choices, or technical context\n"
    "- Learned patterns, procedures, or environment details\n"
    "- Anything the agent should recall in future conversations\n\n"
    "Return ONLY a JSON object with a single key \"facts\" whose value is an array of strings — one entry per fact. "
    "Keep each fact self-contained and concise.\n"
    "Example: {\"facts\": [\"User prefers concise responses\"]}\n"
    "Return {\"facts\": []} if nothing is worth extracting.\n\n"
    "Do NOT include:\n"
    "- Temporary task details or debugging steps\n"
    "- Information that only matters for the current conversation\n"
    "- Raw tool outputs or error messages"
)


def _serialize_messages(messages: list[Any]) -> str:
    """Serialize messages to labeled text for the extraction prompt."""
    parts: list[str] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = m.get("role", "unknown")
        content = m.get("content", "")
        if isinstance(content, str):
            text = content
        else:
            text = json.dumps(content, default=str)
        if len(text) > 2000:
            text = text[:2000] + "... [truncated]"
        parts.append(f"[{role}]: {text}")
    return "\n\n".join(parts)


async def extract_facts(
    messages: list[Any],
    api_key: str,
    *,
    model: str = DEFAULT_AUX_MODEL,
    provider: str = "anthropic",
    base_url: str | None = None,
) -> tuple[list[str], TokenUsage]:
    """Extract durable facts from a conversation segment.

    Returns (facts, usage). Returns ([], TokenUsage()) on any failure.
    """
    serialized = _serialize_messages(messages)
    if not serialized.strip():
        return [], TokenUsage()

    try:
        if is_openai_compat(provider):
            resp = await call_openai(
                api_key, model,
                [
                    {"role": "system", "content": EXTRACTION_PROMPT},
                    {"role": "user", "content": serialized},
                ],
                [],
                max_output_tokens=1024,
                base_url=base_url,
                response_format={"type": "json_object"},
            )
            usage = resp.usage
            raw = (resp.text_content or "").strip()
        else:
            resp = await call_anthropic(
                api_key, model,
                [{"role": "user", "content": serialized}],
                [],
                EXTRACTION_PROMPT,
                max_output_tokens=1024,
            )
            usage = resp.usage
            raw = (resp.text_content or "").strip()
    except Exception:
        logger.warning("Fact extraction failed, skipping", exc_info=True)
        return [], TokenUsage()

    parsed = _parse_llm_json(raw)
    if parsed is None:
        logger.warning("extraction: non-JSON response: %s", raw[:200])
        return [], usage

    # Unwrap {"facts": [...]} if the model returned an object wrapper.
    if isinstance(parsed, dict):
        parsed = next((v for v in parsed.values() if isinstance(v, list)), [])
    if not isinstance(parsed, list):
        return [], usage
    facts = parsed

    # Filter: must be non-empty strings that pass content scanning
    clean: list[str] = []
    for fact in facts:
        if not isinstance(fact, str) or not fact.strip():
            continue
        violation = scan_memory_content(fact.strip())
        if violation:
            logger.debug("Extraction fact blocked: %s", violation)
            continue
        clean.append(fact.strip())

    return clean, usage


async def save_extracted_facts(
    facts: list[str],
    workspace_dir: str,
    source: str = "extraction",
    workspace_id: str | None = None,
) -> int:
    """Save extracted facts to the memory DB. Returns count saved.

    Args:
        facts: List of fact strings to save.
        workspace_dir: Path to the workspace directory.
        source: Source label — 'extraction', 'reflection', etc.
        workspace_id: Tag each saved fact with this workspace. None means
            the fact is global (Phase 3 semantics — applies everywhere,
            no retrieval boost from any workspace). Reflection/extraction
            callers pass the active workspace_id so learned facts rank
            higher in that workspace's future searches, while remaining
            discoverable from every other workspace.
    """
    if not facts:
        return 0

    conn = get_memory_db(workspace_dir)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    saved = 0

    for fact in facts:
        # Exact duplicate check
        existing = conn.execute(
            "SELECT 1 FROM memories WHERE content = ? AND status = 'active'",
            (fact,),
        ).fetchone()
        if existing:
            continue

        memory_id = uuid.uuid4().hex[:12]
        conn.execute(
            "INSERT INTO memories (memory_id, content, status, source, workspace_id, created_at, updated_at) "
            "VALUES (?, ?, 'active', ?, ?, ?, ?)",
            (memory_id, fact, source, workspace_id, now, now),
        )
        saved += 1

    if saved:
        conn.commit()

    return saved
