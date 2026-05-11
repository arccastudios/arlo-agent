"""memory.update tool — manages USER.md (user profile).

For all other memory (facts, decisions, context), the unified memory tool
handles save/search/update/pin/unpin/delete via the DB.
"""

from __future__ import annotations

import os
import tempfile
from typing import Any

from ..memory.scanning import scan_memory_content as _scan_memory_content
from .registry import HarnessTool, HarnessToolError, ToolContext


# ---------------------------------------------------------------------------
# Atomic write helper
# ---------------------------------------------------------------------------

def _atomic_write(path: str, content: str) -> None:
    """Write via temp file + os.replace for crash safety."""
    dir_name = os.path.dirname(path)
    fd, tmp_path = tempfile.mkstemp(dir=dir_name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _read_or_empty(file_path: str) -> str:
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    except (FileNotFoundError, OSError):
        return ""


# ---------------------------------------------------------------------------
# Tool
# ---------------------------------------------------------------------------

async def _memory_run(
    input: dict[str, Any], context: ToolContext
) -> dict[str, Any]:
    action = input.get("action", "")
    file_path = os.path.join(context.config.workspace_dir, "memory", "USER.md")
    current = _read_or_empty(file_path)

    if action == "add":
        content = input.get("content")
        if not content:
            raise HarnessToolError(
                "INVALID_INPUT", "content is required for add action."
            )
        violation = _scan_memory_content(content)
        if violation:
            raise HarnessToolError("CONTENT_BLOCKED", violation)
        updated = current.rstrip() + "\n" + content.strip() + "\n"

    elif action == "replace":
        old_text = input.get("old_text", "")
        new_text = input.get("new_text", "")
        if not old_text or not new_text:
            raise HarnessToolError(
                "INVALID_INPUT",
                "old_text and new_text are required for replace action.",
            )
        if old_text not in current:
            raise HarnessToolError(
                "TEXT_NOT_FOUND",
                f'"{old_text}" not found in USER.md.',
            )
        violation = _scan_memory_content(new_text)
        if violation:
            raise HarnessToolError("CONTENT_BLOCKED", violation)
        updated = current.replace(old_text, new_text)

    elif action == "remove":
        old_text = input.get("old_text", "")
        if not old_text:
            raise HarnessToolError(
                "INVALID_INPUT", "old_text is required for remove action."
            )
        if old_text not in current:
            raise HarnessToolError(
                "TEXT_NOT_FOUND",
                f'"{old_text}" not found in USER.md.',
            )
        updated = "\n".join(
            line for line in current.split("\n") if old_text not in line
        )
    else:
        raise HarnessToolError("INVALID_INPUT", f'Unknown action "{action}".')

    _atomic_write(file_path, updated)
    return {"status": "saved", "file": "USER.md"}


memory_tool = HarnessTool(
    id="memory.update",
    description=(
        "Update user profile (USER.md). Use when the user shares personal info, "
        "preferences, or communication style.\n\n"
        "For all other memory (facts, decisions, context), use the memory tool instead."
    ),
    parameters={
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["add", "replace", "remove"],
                "description": (
                    "add = append entry. replace = swap old_text with new_text. "
                    "remove = delete entry containing old_text."
                ),
            },
            "content": {
                "type": "string",
                "description": 'New content to add (for "add" action).',
            },
            "old_text": {
                "type": "string",
                "description": (
                    'Text to find (for "replace" and "remove" actions). '
                    "Substring match."
                ),
            },
            "new_text": {
                "type": "string",
                "description": 'Replacement text (for "replace" action).',
            },
        },
        "required": ["action"],
    },
    run=_memory_run,
)
