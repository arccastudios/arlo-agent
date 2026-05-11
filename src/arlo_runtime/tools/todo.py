"""todo.manage tool — port of tools/todo-tool.ts."""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from typing import Any

from .registry import HarnessTool, HarnessToolError, ToolContext


def _todo_path(workspace_dir: str) -> str:
    return os.path.join(workspace_dir, "todo.json")


def _load_todos(workspace_dir: str) -> list[dict[str, Any]]:
    path = _todo_path(workspace_dir)
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return []


def _save_todos(workspace_dir: str, todos: list[dict[str, Any]]) -> None:
    with open(_todo_path(workspace_dir), "w", encoding="utf-8") as f:
        json.dump(todos, f, indent=2)


async def _todo_run(
    input: dict[str, Any], context: ToolContext
) -> dict[str, Any]:
    action = input.get("action", "")
    ws = context.config.workspace_dir

    if action == "list":
        todos = _load_todos(ws)
        return {"items": todos, "total": len(todos)}

    elif action == "add":
        text = input.get("text", "")
        if not text or not text.strip():
            raise HarnessToolError(
                "INVALID_INPUT", "text is required for add action."
            )
        todos = _load_todos(ws)
        item = {
            "id": uuid.uuid4().hex[:8],
            "text": text.strip(),
            "status": "pending",
            "createdAt": datetime.now(timezone.utc).isoformat(),
        }
        todos.append(item)
        _save_todos(ws, todos)
        return {"status": "added", "item": item}

    elif action == "update":
        item_id = input.get("id", "")
        status = input.get("status", "")
        if not item_id:
            raise HarnessToolError(
                "INVALID_INPUT", "id is required for update action."
            )
        if status not in ("pending", "in_progress", "done"):
            raise HarnessToolError(
                "INVALID_INPUT",
                "status must be pending, in_progress, or done.",
            )
        todos = _load_todos(ws)
        item = next((t for t in todos if t["id"] == item_id), None)
        if item is None:
            raise HarnessToolError("NOT_FOUND", f'Todo "{item_id}" not found.')
        item["status"] = status
        _save_todos(ws, todos)
        return {"status": "updated", "item": item}

    elif action == "remove":
        item_id = input.get("id", "")
        if not item_id:
            raise HarnessToolError(
                "INVALID_INPUT", "id is required for remove action."
            )
        todos = _load_todos(ws)
        idx = next(
            (i for i, t in enumerate(todos) if t["id"] == item_id), None
        )
        if idx is None:
            raise HarnessToolError("NOT_FOUND", f'Todo "{item_id}" not found.')
        removed = todos.pop(idx)
        _save_todos(ws, todos)
        return {"status": "removed", "item": removed}

    elif action == "clear":
        todos = _load_todos(ws)
        remaining = [t for t in todos if t["status"] != "done"]
        cleared = len(todos) - len(remaining)
        _save_todos(ws, remaining)
        return {"status": "cleared", "cleared": cleared, "remaining": len(remaining)}

    else:
        raise HarnessToolError("INVALID_INPUT", f'Unknown action "{action}".')


todo_tool = HarnessTool(
    id="todo.manage",
    description=(
        "Manage a task list for planning and tracking multi-step work. "
        "Use this to break complex tasks into steps before starting, "
        "then update as you go."
    ),
    parameters={
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["add", "update", "remove", "list", "clear"],
                "description": (
                    "add = new item. update = change status. "
                    "remove = delete item. list = show all. "
                    "clear = remove all done items."
                ),
            },
            "text": {
                "type": "string",
                "description": "Task description (for add action).",
            },
            "id": {
                "type": "string",
                "description": "Task ID (for update and remove actions).",
            },
            "status": {
                "type": "string",
                "enum": ["pending", "in_progress", "done"],
                "description": "New status (for update action).",
            },
        },
        "required": ["action"],
    },
    run=_todo_run,
)
