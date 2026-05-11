"""file.read, file.write, file.edit tools — port of tools/file-tools.ts."""

from __future__ import annotations

import os
from typing import Any

from ..types import JobConstraints
from .registry import HarnessTool, HarnessToolError, ToolContext

DEFAULT_MAX_OUTPUT_BYTES = 50_000
FORBIDDEN_PATH_PREFIXES = ("/etc/", "/sys/", "/proc/", "/dev/", "/boot/")


def _file_sandbox_policy(
    input: dict[str, Any], constraints: JobConstraints
) -> None:
    if not constraints.sandboxed:
        return
    file_path = input.get("path", "")
    if file_path:
        for prefix in FORBIDDEN_PATH_PREFIXES:
            if file_path.startswith(prefix):
                raise HarnessToolError(
                    "SANDBOX_REQUIRED",
                    f"File path {file_path} is not allowed in sandbox mode.",
                )


# ---------------------------------------------------------------------------
# file.read
# ---------------------------------------------------------------------------

async def _file_read_run(
    input: dict[str, Any], context: ToolContext
) -> dict[str, Any]:
    file_path = input.get("path", "")
    if not file_path:
        raise HarnessToolError("INVALID_INPUT", "path is required.")

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
    except FileNotFoundError:
        raise HarnessToolError("FILE_NOT_FOUND", f"File not found: {file_path}")
    except PermissionError:
        raise HarnessToolError("PERMISSION_DENIED", f"Permission denied: {file_path}")
    except OSError as exc:
        raise HarnessToolError("FILE_READ_ERROR", f"Failed to read file: {exc}")

    lines = content.split("\n")
    start_line = int(input.get("startLine") or input.get("start_line") or 1)
    end_line = int(input.get("endLine") or input.get("end_line") or len(lines))
    sliced = lines[max(0, start_line - 1) : end_line]
    result = "\n".join(sliced)

    max_bytes = getattr(context.config, "max_output_bytes", DEFAULT_MAX_OUTPUT_BYTES)
    truncated = len(result) > max_bytes
    if truncated:
        result = result[:max_bytes]

    return {
        "path": file_path,
        "content": result,
        "lineCount": len(sliced),
        "totalLines": len(lines),
        "truncated": truncated,
    }


file_read_tool = HarnessTool(
    id="file.read",
    description="Read a file. Returns file content as text.",
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Absolute file path."},
            "startLine": {
                "type": "number",
                "description": "Optional 1-indexed start line.",
            },
            "endLine": {
                "type": "number",
                "description": "Optional 1-indexed end line.",
            },
        },
        "required": ["path"],
    },
    run=_file_read_run,
    policy=_file_sandbox_policy,
)


# ---------------------------------------------------------------------------
# file.write
# ---------------------------------------------------------------------------

async def _file_write_run(
    input: dict[str, Any], context: ToolContext
) -> dict[str, Any]:
    file_path = input.get("path", "")
    content = input.get("content")
    if not file_path:
        raise HarnessToolError("INVALID_INPUT", "path is required.")
    if not isinstance(content, str):
        raise HarnessToolError("INVALID_INPUT", "content is required.")

    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
    except PermissionError:
        raise HarnessToolError("PERMISSION_DENIED", f"Permission denied: {file_path}")
    except OSError as exc:
        raise HarnessToolError("FILE_WRITE_ERROR", f"Failed to write file: {exc}")

    return {
        "path": file_path,
        "bytesWritten": len(content.encode("utf-8")),
    }


file_write_tool = HarnessTool(
    id="file.write",
    description="Write content to a file (creates or overwrites).",
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Absolute file path."},
            "content": {
                "type": "string",
                "description": "File content to write.",
            },
        },
        "required": ["path", "content"],
    },
    run=_file_write_run,
    policy=_file_sandbox_policy,
)


# ---------------------------------------------------------------------------
# file.edit
# ---------------------------------------------------------------------------

async def _file_edit_run(
    input: dict[str, Any], context: ToolContext
) -> dict[str, Any]:
    file_path = input.get("path", "")
    old_text = input.get("oldText") or input.get("old_text", "")
    new_text = input.get("newText") or input.get("new_text", "")
    if not file_path or not isinstance(old_text, str) or not isinstance(new_text, str):
        raise HarnessToolError(
            "INVALID_INPUT", "path, oldText, and newText are required."
        )

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
    except FileNotFoundError:
        raise HarnessToolError("FILE_NOT_FOUND", f"File not found: {file_path}")
    except OSError as exc:
        raise HarnessToolError("FILE_READ_ERROR", f"Failed to read file: {exc}")

    idx = content.find(old_text)
    if idx == -1:
        raise HarnessToolError(
            "TEXT_NOT_FOUND", f"Could not find the specified text in {file_path}."
        )

    updated = content[:idx] + new_text + content[idx + len(old_text) :]
    try:
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(updated)
    except OSError as exc:
        raise HarnessToolError("FILE_WRITE_ERROR", f"Failed to write file: {exc}")

    return {"path": file_path, "replaced": True}


file_edit_tool = HarnessTool(
    id="file.edit",
    description="Replace a substring in a file.",
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Absolute file path."},
            "oldText": {
                "type": "string",
                "description": "Exact text to find.",
            },
            "newText": {
                "type": "string",
                "description": "Replacement text.",
            },
        },
        "required": ["path", "oldText", "newText"],
    },
    run=_file_edit_run,
    policy=_file_sandbox_policy,
)
