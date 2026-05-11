"""Context compression — port of context-compression.ts.

Uses the auxiliary model (configured via CP routing) for summarization.
Includes post-compression sanitization (orphaned tool calls/results) and
memory reload after compression.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any

from .providers import TokenUsage, _add_usage, call_anthropic, call_openai, is_openai_compat

logger = logging.getLogger("arlo_runtime")

DEFAULT_AUX_MODEL = "claude-haiku-4-5-20251001"

COMPRESSION_SUMMARY_PROMPT = (
    "Summarize the following conversation segment concisely. "
    "Focus on: what tools were called, key results, decisions made, "
    "and any errors encountered. Keep it under 500 words. "
    "Do not include tool call IDs or raw JSON — just the narrative."
)


def _align_boundary_forward(messages: list[Any], idx: int) -> int:
    """Move forward past tool result messages to avoid splitting pairs."""
    i = idx
    while i < len(messages):
        msg = messages[i]
        if not isinstance(msg, dict):
            break
        # OpenAI tool result
        if msg.get("role") == "tool":
            i += 1
            continue
        # Anthropic tool result
        if msg.get("role") == "user" and isinstance(msg.get("content"), list):
            has_tool_result = any(
                isinstance(b, dict) and b.get("type") == "tool_result"
                for b in msg["content"]
            )
            if has_tool_result:
                i += 1
                continue
        break
    return i


def _align_boundary_backward(messages: list[Any], idx: int) -> int:
    """Move backward to include full tool_call + result groups."""
    i = idx
    while i > 0:
        prev = messages[i - 1]
        if not isinstance(prev, dict):
            break
        # OpenAI: assistant with tool_calls
        if prev.get("role") == "assistant" and prev.get("tool_calls"):
            i -= 1
            continue
        # Anthropic: assistant with tool_use blocks
        if prev.get("role") == "assistant" and isinstance(prev.get("content"), list):
            has_tool_use = any(
                isinstance(b, dict) and b.get("type") == "tool_use"
                for b in prev["content"]
            )
            if has_tool_use:
                i -= 1
                continue
        break
    return i


def _sanitize_compressed(messages: list[Any]) -> list[Any]:
    """Post-compression sanitization — remove orphaned tool calls/results.

    After compression, some tool_result messages may lack their preceding
    tool_use (or vice versa). This confuses LLMs. Remove orphans.
    """
    # Collect all tool_use IDs and tool_result IDs
    tool_use_ids: set[str] = set()
    tool_result_ids: set[str] = set()

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        # Anthropic format
        if isinstance(msg.get("content"), list):
            for block in msg["content"]:
                if isinstance(block, dict):
                    if block.get("type") == "tool_use":
                        tool_use_ids.add(block.get("id", ""))
                    elif block.get("type") == "tool_result":
                        tool_result_ids.add(block.get("tool_use_id", ""))
        # OpenAI format
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                if isinstance(tc, dict):
                    tool_use_ids.add(tc.get("id", ""))
        if msg.get("role") == "tool":
            tool_result_ids.add(msg.get("tool_call_id", ""))

    # Find orphans
    orphan_result_ids = tool_result_ids - tool_use_ids
    orphan_use_ids = tool_use_ids - tool_result_ids

    if not orphan_result_ids and not orphan_use_ids:
        return messages

    # Filter out orphaned messages
    cleaned: list[Any] = []
    for msg in messages:
        if not isinstance(msg, dict):
            cleaned.append(msg)
            continue

        # OpenAI orphan tool result
        if msg.get("role") == "tool" and msg.get("tool_call_id") in orphan_result_ids:
            continue

        # Anthropic orphan tool result in user message
        if msg.get("role") == "user" and isinstance(msg.get("content"), list):
            filtered_content = [
                b for b in msg["content"]
                if not (
                    isinstance(b, dict)
                    and b.get("type") == "tool_result"
                    and b.get("tool_use_id") in orphan_result_ids
                )
            ]
            if not filtered_content:
                continue
            msg = {**msg, "content": filtered_content}

        # OpenAI orphan tool_calls in assistant
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            filtered_calls = [
                tc for tc in msg["tool_calls"]
                if not (isinstance(tc, dict) and tc.get("id") in orphan_use_ids)
            ]
            if msg.get("content") or filtered_calls:
                msg = {**msg, "tool_calls": filtered_calls or None}
                if not msg.get("tool_calls"):
                    msg.pop("tool_calls", None)
            else:
                continue

        # Anthropic orphan tool_use in assistant
        if msg.get("role") == "assistant" and isinstance(msg.get("content"), list):
            filtered_content = [
                b for b in msg["content"]
                if not (
                    isinstance(b, dict)
                    and b.get("type") == "tool_use"
                    and b.get("id") in orphan_use_ids
                )
            ]
            if not filtered_content:
                continue
            msg = {**msg, "content": filtered_content}

        cleaned.append(msg)

    return cleaned


async def _summarize_messages(
    middle: list[Any],
    api_key: str,
    model: str = DEFAULT_AUX_MODEL,
    provider: str = "anthropic",
    base_url: str | None = None,
) -> tuple[str, TokenUsage]:
    """Use auxiliary model to summarize the middle segment. Returns (summary, usage).

    Retries once on transient failure. Raises on exhaustion — caller must handle
    gracefully rather than substituting a placeholder (which would silently discard context).
    """
    serialized_parts: list[str] = []
    for m in middle:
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
        serialized_parts.append(f"[{role}]: {text}")

    serialized = "\n\n".join(serialized_parts)

    last_exc: Exception | None = None
    for attempt in range(1, 3):  # 2 attempts
        try:
            if is_openai_compat(provider):
                resp = await call_openai(
                    api_key, model,
                    [
                        {"role": "system", "content": COMPRESSION_SUMMARY_PROMPT},
                        {"role": "user", "content": serialized},
                    ],
                    [],
                    max_output_tokens=1024,
                    base_url=base_url,
                )
                return resp.text_content or "", resp.usage
            else:
                resp = await call_anthropic(
                    api_key, model,
                    [{"role": "user", "content": serialized}],
                    [],
                    COMPRESSION_SUMMARY_PROMPT,
                    max_output_tokens=1024,
                )
                return resp.text_content or "", resp.usage
        except Exception as exc:
            last_exc = exc
            if attempt < 2:
                logger.warning("Summarization attempt %d failed, retrying in 1s: %s", attempt, exc)
                await asyncio.sleep(1.0)

    raise last_exc or RuntimeError("Summarization failed after retries")


async def compress_if_needed(
    messages: list[Any],
    *,
    api_key: str,
    model: str = DEFAULT_AUX_MODEL,
    provider: str = "anthropic",
    base_url: str | None = None,
    message_threshold: int = 40,
    keep_first: int = 3,
    keep_last: int = 8,
    workspace_id: str | None = None,
    workspace_dir: str | None = None,
) -> tuple[list[Any], bool, TokenUsage]:
    """Compress the middle of the message array if it exceeds threshold.

    Returns (messages, was_compressed, usage).
    """
    if len(messages) <= message_threshold:
        return messages, False, TokenUsage()

    # #60 fix: OpenAI always puts the system prompt at messages[0]. keep_first
    # counts it as one of the preserved head messages, so keep_first=3 normally
    # preserves it. But if keep_first is set to 0 (or the system message is the
    # only message at a very low threshold), it would be cut. Ensure we always
    # preserve at least the system message when it's present.
    effective_keep_first = keep_first
    if (
        messages
        and isinstance(messages[0], dict)
        and messages[0].get("role") == "system"
    ):
        effective_keep_first = max(effective_keep_first, 1)

    start_cut = _align_boundary_forward(messages, effective_keep_first)
    end_cut = _align_boundary_backward(messages, len(messages) - keep_last)

    if end_cut <= start_cut + 2:
        return messages, False, TokenUsage()

    head = messages[:start_cut]
    middle = messages[start_cut:end_cut]
    tail = messages[end_cut:]

    total_usage = TokenUsage()

    # Extract durable facts before discarding messages
    if workspace_dir:
        try:
            from .extraction import extract_facts, save_extracted_facts

            facts, extraction_usage = await extract_facts(middle, api_key, model=model, provider=provider, base_url=base_url)
            total_usage = _add_usage(total_usage, extraction_usage)
            if facts:
                saved = await save_extracted_facts(
                    facts, workspace_dir, workspace_id=workspace_id
                )
                logger.info(
                    "Extraction: saved %d fact(s) before compression workspace_id=%s",
                    saved, workspace_id or "-",
                )
        except Exception:
            logger.warning("Pre-compression extraction failed, continuing", exc_info=True)

    # #59 fix: if summarization fails after retries, skip compression entirely and
    # return the original messages unchanged. Preserving context is always better
    # than replacing it with a placeholder. The next iteration will try again.
    try:
        summary, summary_usage = await _summarize_messages(
            middle, api_key, model=model, provider=provider, base_url=base_url
        )
        total_usage = _add_usage(total_usage, summary_usage)
    except Exception as exc:
        logger.warning(
            "compress_if_needed: summarization failed after retries — skipping compression "
            "to preserve context (%d messages). Next iteration will try again. Error: %s",
            len(middle), exc,
        )
        return messages, False, total_usage

    summary_message = {
        "role": "user",
        "content": (
            f"[Context Summary — {len(middle)} messages compressed]\n\n{summary}"
        ),
    }

    result = [*head, summary_message, *tail]

    # Post-compression sanitization
    result = _sanitize_compressed(result)

    # Memory reload after compression — pinned entries from DB
    if workspace_dir:
        try:
            from ..memory.db import get_memory_db

            conn = get_memory_db(workspace_dir)
            rows = conn.execute(
                "SELECT content FROM memories WHERE status = 'active' AND pinned = 1 "
                "ORDER BY created_at"
            ).fetchall()
            if rows:
                pinned = "\n".join(f"- {r[0]}" for r in rows)
                result.append(
                    {
                        "role": "user",
                        "content": (
                            "[Memory refresh after compression]\n\n"
                            f"{pinned}"
                        ),
                    }
                )
        except Exception:
            pass

    return result, True, total_usage
