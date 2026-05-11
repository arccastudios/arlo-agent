"""skill.manage tool + skill discovery — port of tools/skill-tool.ts + skills.ts."""

from __future__ import annotations

import os
import re
import shutil
from typing import Any

from .registry import HarnessTool, HarnessToolError, ToolContext

SKILL_FILENAME = "SKILL.md"


# ---------------------------------------------------------------------------
# Skill discovery (port of skills.ts)
# ---------------------------------------------------------------------------

class ParsedSkill:
    __slots__ = ("name", "description", "path")

    def __init__(self, name: str, description: str | None, path: str) -> None:
        self.name = name
        self.description = description
        self.path = path


def _parse_skill_markdown(markdown: str) -> tuple[str | None, str | None]:
    """Parse name (first # heading) and description (first non-heading line)."""
    lines = [line.strip() for line in markdown.split("\n")]
    name: str | None = None
    description: str | None = None

    for line in lines:
        if line.startswith("# ") and name is None:
            name = line[2:].strip()
        elif line and not line.startswith("#") and not line.startswith("```"):
            if description is None:
                description = line

    return name, description


def discover_skills(skill_dirs: list[str]) -> list[ParsedSkill]:
    """Scan directories for SKILL.md files. Returns sorted list."""
    resolved: dict[str, ParsedSkill] = {}

    for base_dir in skill_dirs:
        root = base_dir.strip()
        if not root:
            continue

        try:
            entries = os.listdir(root)
        except OSError:
            continue

        for entry in entries:
            skill_path = os.path.join(root, entry, SKILL_FILENAME)
            try:
                with open(skill_path, "r", encoding="utf-8") as f:
                    content = f.read()
            except OSError:
                continue

            name, description = _parse_skill_markdown(content)
            skill_name = name or entry
            resolved[skill_name] = ParsedSkill(
                name=skill_name, description=description, path=skill_path
            )

    return sorted(resolved.values(), key=lambda s: s.name)


# ---------------------------------------------------------------------------
# Name validation
# ---------------------------------------------------------------------------

_VALID_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


def _validate_name(name: Any) -> str:
    if not isinstance(name, str) or not name.strip():
        raise HarnessToolError("INVALID_INPUT", "name is required.")
    clean = re.sub(r"\s+", "-", name.strip().lower())
    if not _VALID_NAME.match(clean):
        raise HarnessToolError(
            "INVALID_INPUT",
            f'Invalid skill name "{clean}". Use lowercase alphanumeric, hyphens, underscores.',
        )
    return clean


# ---------------------------------------------------------------------------
# Tool
# ---------------------------------------------------------------------------

def _skills_dir(workspace_dir: str) -> str:
    return os.path.join(workspace_dir, "skills")


def _skill_path(workspace_dir: str, name: str) -> str:
    return os.path.join(_skills_dir(workspace_dir), name, SKILL_FILENAME)


async def _skill_run(
    input: dict[str, Any], context: ToolContext
) -> dict[str, Any]:
    action = input.get("action", "")
    ws = context.config.workspace_dir

    if action == "list":
        skills = discover_skills([_skills_dir(ws)])
        if not skills:
            return {"skills": [], "message": "No skills yet."}
        return {
            "skills": [
                {
                    "name": s.name,
                    "description": s.description,
                    "path": s.path,
                }
                for s in skills
            ]
        }

    elif action == "create":
        name = _validate_name(input.get("name"))
        content = input.get("content")
        if not content:
            raise HarnessToolError(
                "INVALID_INPUT", "content is required for create action."
            )
        file_path = _skill_path(ws, name)
        if os.path.exists(file_path):
            raise HarnessToolError(
                "ALREADY_EXISTS",
                f'Skill "{name}" already exists. Use update to modify it.',
            )
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content.strip() + "\n")
        return {"status": "created", "name": name, "path": file_path}

    elif action == "update":
        name = _validate_name(input.get("name"))
        content = input.get("content")
        if not content:
            raise HarnessToolError(
                "INVALID_INPUT", "content is required for update action."
            )
        file_path = _skill_path(ws, name)
        if not os.path.exists(file_path):
            raise HarnessToolError(
                "NOT_FOUND", f'Skill "{name}" not found. Use create first.'
            )
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content.strip() + "\n")
        return {"status": "updated", "name": name, "path": file_path}

    elif action == "view":
        name = _validate_name(input.get("name"))
        file_path = _skill_path(ws, name)
        if not os.path.exists(file_path):
            raise HarnessToolError("NOT_FOUND", f'Skill "{name}" not found.')
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
        return {"name": name, "content": content, "path": file_path}

    elif action == "patch":
        name = _validate_name(input.get("name"))
        old_string = input.get("old_string")
        new_string = input.get("new_string")
        if not old_string or new_string is None:
            raise HarnessToolError(
                "INVALID_INPUT", "old_string and new_string are required for patch."
            )
        file_path = _skill_path(ws, name)
        if not os.path.exists(file_path):
            raise HarnessToolError("NOT_FOUND", f'Skill "{name}" not found.')
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
        if old_string not in content:
            raise HarnessToolError(
                "NOT_FOUND", "old_string not found in skill content."
            )
        patched = content.replace(old_string, new_string, 1)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(patched)
        return {"status": "patched", "name": name, "path": file_path}

    elif action == "delete":
        name = _validate_name(input.get("name"))
        dir_path = os.path.dirname(_skill_path(ws, name))
        if not os.path.exists(dir_path):
            raise HarnessToolError("NOT_FOUND", f'Skill "{name}" not found.')
        shutil.rmtree(dir_path)
        return {"status": "deleted", "name": name}

    else:
        raise HarnessToolError("INVALID_INPUT", f'Unknown action "{action}".')


skill_tool = HarnessTool(
    id="skill.manage",
    description=(
        "Manage reusable skills (your procedural memory). Skills are markdown procedures "
        "you create from experience and reuse on similar future tasks.\n\n"
        "WHEN TO CREATE A SKILL:\n"
        "- You completed a complex task (5+ tool calls) successfully\n"
        "- You discovered a workaround after errors or dead ends\n"
        "- The user corrected your approach and the correction worked\n"
        "- You figured out a non-trivial workflow worth replicating\n\n"
        "WHEN TO UPDATE A SKILL:\n"
        "- You used a skill but found a better approach\n"
        "- A step in the skill is now outdated or broken\n"
        "- The user gave feedback that changes the procedure\n\n"
        "Use 'patch' for small fixes (token-efficient). Use 'update' for major rewrites."
    ),
    parameters={
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["create", "update", "patch", "delete", "list", "view"],
                "description": (
                    "create = new skill. update = full rewrite. patch = targeted fix. "
                    "delete = remove. list = show all. view = read full content."
                ),
            },
            "name": {
                "type": "string",
                "description": (
                    "Skill name (kebab-case). Required for create, update, patch, delete, view."
                ),
            },
            "content": {
                "type": "string",
                "description": (
                    "Markdown content for the skill. Required for create and update. "
                    "Start with '# Skill Name' heading, then a one-line description, "
                    "then the procedure."
                ),
            },
            "old_string": {
                "type": "string",
                "description": "Text to find in skill content (for patch).",
            },
            "new_string": {
                "type": "string",
                "description": "Replacement text (for patch).",
            },
        },
        "required": ["action"],
    },
    run=_skill_run,
)
