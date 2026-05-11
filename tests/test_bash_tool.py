"""Tests for the bash.exec tool."""

from dataclasses import dataclass

import pytest

from arlo_runtime.tools.bash import create_bash_tool
from arlo_runtime.tools.registry import HarnessToolError, ToolContext
from arlo_runtime.types import JobConstraints


@dataclass
class _FakeConfig:
    max_output_bytes: int = 32_768
    workspace_dir: str = ""


def _make_context(workspace_dir: str) -> ToolContext:
    config = _FakeConfig(workspace_dir=workspace_dir)
    return ToolContext(config=config, timeout_ms=5000)


@pytest.mark.asyncio
async def test_basic_execution(workspace_dir):
    tool = create_bash_tool()
    ctx = _make_context(workspace_dir)
    result = await tool.run({"command": "echo hello"}, ctx)
    assert "hello" in result["stdout"]
    assert result["exitCode"] == 0


@pytest.mark.asyncio
async def test_policy_blocks_dangerous(workspace_dir):
    tool = create_bash_tool()
    constraints = JobConstraints(sandboxed=True)

    with pytest.raises(HarnessToolError) as exc_info:
        tool.policy({"command": "rm -rf /"}, constraints)

    assert exc_info.value.code == "DANGEROUS_COMMAND"


@pytest.mark.asyncio
async def test_policy_blocks_network_when_disabled(workspace_dir):
    tool = create_bash_tool()
    constraints = JobConstraints(allowNetwork=False)

    with pytest.raises(HarnessToolError) as exc_info:
        tool.policy({"command": "curl https://example.com"}, constraints)

    assert exc_info.value.code == "NETWORK_DISABLED"


@pytest.mark.asyncio
async def test_policy_allows_safe_commands(workspace_dir):
    tool = create_bash_tool()
    constraints = JobConstraints(sandboxed=True)
    # Should not raise
    tool.policy({"command": "ls -la"}, constraints)
