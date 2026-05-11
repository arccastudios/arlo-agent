"""Tests for skill.manage tool actions — view, patch, and edge cases."""

import os

import pytest

from arlo_runtime.config import load_runtime_config
from arlo_runtime.tools.registry import ToolContext
from arlo_runtime.tools.skills import _skill_run


def _ctx(env_vars, workspace_dir: str) -> ToolContext:
    config = load_runtime_config()
    return ToolContext(config=config, timeout_ms=30000)


def _create_skill(workspace_dir: str, name: str, content: str) -> str:
    """Helper to create a skill on disk."""
    skill_dir = os.path.join(workspace_dir, "skills", name)
    os.makedirs(skill_dir, exist_ok=True)
    path = os.path.join(skill_dir, "SKILL.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return path


# ---------------------------------------------------------------------------
# view action
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_view_returns_content(workspace_dir, env_vars):
    content = "# Deploy Webhook\nSets up a Cal.com webhook.\n\n## Steps\n1. Create handler\n"
    _create_skill(workspace_dir, "deploy-webhook", content)

    result = await _skill_run(
        {"action": "view", "name": "deploy-webhook"}, _ctx(env_vars, workspace_dir)
    )
    assert result["name"] == "deploy-webhook"
    assert result["content"] == content
    assert "path" in result


@pytest.mark.asyncio
async def test_view_not_found(workspace_dir, env_vars):
    with pytest.raises(Exception, match="not found"):
        await _skill_run(
            {"action": "view", "name": "nonexistent"}, _ctx(env_vars, workspace_dir)
        )


# ---------------------------------------------------------------------------
# patch action
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_patch_replaces_text(workspace_dir, env_vars):
    content = "# My Skill\nStep 1: Run npm install\nStep 2: Run npm test\n"
    path = _create_skill(workspace_dir, "my-skill", content)

    result = await _skill_run(
        {
            "action": "patch",
            "name": "my-skill",
            "old_string": "npm install",
            "new_string": "npm ci",
        },
        _ctx(env_vars, workspace_dir),
    )
    assert result["status"] == "patched"

    with open(path, "r") as f:
        patched = f.read()
    assert "npm ci" in patched
    assert "npm install" not in patched
    assert "npm test" in patched


@pytest.mark.asyncio
async def test_patch_replaces_only_first_occurrence(workspace_dir, env_vars):
    content = "# Skill\nfoo bar\nfoo baz\n"
    path = _create_skill(workspace_dir, "multi-match", content)

    await _skill_run(
        {
            "action": "patch",
            "name": "multi-match",
            "old_string": "foo",
            "new_string": "qux",
        },
        _ctx(env_vars, workspace_dir),
    )

    with open(path, "r") as f:
        patched = f.read()
    assert patched.count("qux") == 1
    assert patched.count("foo") == 1


@pytest.mark.asyncio
async def test_patch_skill_not_found(workspace_dir, env_vars):
    with pytest.raises(Exception, match="not found"):
        await _skill_run(
            {
                "action": "patch",
                "name": "nonexistent",
                "old_string": "a",
                "new_string": "b",
            },
            _ctx(env_vars, workspace_dir),
        )


@pytest.mark.asyncio
async def test_patch_old_string_not_found(workspace_dir, env_vars):
    _create_skill(workspace_dir, "test-skill", "# Skill\nHello world\n")

    with pytest.raises(Exception, match="old_string not found"):
        await _skill_run(
            {
                "action": "patch",
                "name": "test-skill",
                "old_string": "does not exist",
                "new_string": "replacement",
            },
            _ctx(env_vars, workspace_dir),
        )


@pytest.mark.asyncio
async def test_patch_missing_params(workspace_dir, env_vars):
    _create_skill(workspace_dir, "test-skill", "# Skill\nContent\n")

    with pytest.raises(Exception, match="old_string and new_string"):
        await _skill_run(
            {"action": "patch", "name": "test-skill"},
            _ctx(env_vars, workspace_dir),
        )


# ---------------------------------------------------------------------------
# round trips
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_create_then_view(workspace_dir, env_vars):
    content = "# New Skill\nA brand new skill.\n\n## Steps\n1. Do the thing\n"
    result = await _skill_run(
        {"action": "create", "name": "new-skill", "content": content},
        _ctx(env_vars, workspace_dir),
    )
    assert result["status"] == "created"

    view = await _skill_run(
        {"action": "view", "name": "new-skill"}, _ctx(env_vars, workspace_dir)
    )
    assert "A brand new skill" in view["content"]


@pytest.mark.asyncio
async def test_create_patch_view(workspace_dir, env_vars):
    content = "# Deploy\nStep 1: Run deploy.sh\nStep 2: Verify health\n"
    await _skill_run(
        {"action": "create", "name": "deploy", "content": content},
        _ctx(env_vars, workspace_dir),
    )

    await _skill_run(
        {
            "action": "patch",
            "name": "deploy",
            "old_string": "deploy.sh",
            "new_string": "deploy-v2.sh",
        },
        _ctx(env_vars, workspace_dir),
    )

    view = await _skill_run(
        {"action": "view", "name": "deploy"}, _ctx(env_vars, workspace_dir)
    )
    assert "deploy-v2.sh" in view["content"]
    assert "deploy.sh" not in view["content"]
