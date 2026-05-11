"""Tests for file tools."""

import os
from dataclasses import dataclass

import pytest

from arlo_runtime.tools.files import file_edit_tool, file_read_tool, file_write_tool
from arlo_runtime.tools.registry import HarnessToolError, ToolContext


@dataclass
class _FakeConfig:
    max_output_bytes: int = 50_000
    workspace_dir: str = ""


def _make_context(workspace_dir: str) -> ToolContext:
    config = _FakeConfig(workspace_dir=workspace_dir)
    return ToolContext(config=config, timeout_ms=5000)


@pytest.mark.asyncio
async def test_file_read(workspace_dir):
    # Write a test file
    test_file = os.path.join(workspace_dir, "test.txt")
    with open(test_file, "w") as f:
        f.write("line1\nline2\nline3\n")

    ctx = _make_context(workspace_dir)
    result = await file_read_tool.run({"path": test_file}, ctx)

    assert result["path"] == test_file
    assert "line1" in result["content"]
    assert result["totalLines"] == 4  # trailing newline
    assert result["truncated"] is False


@pytest.mark.asyncio
async def test_file_read_with_line_range(workspace_dir):
    test_file = os.path.join(workspace_dir, "test.txt")
    with open(test_file, "w") as f:
        f.write("line1\nline2\nline3\nline4\nline5\n")

    ctx = _make_context(workspace_dir)
    result = await file_read_tool.run(
        {"path": test_file, "startLine": 2, "endLine": 4}, ctx
    )

    assert "line2" in result["content"]
    assert "line4" in result["content"]
    assert result["lineCount"] == 3


@pytest.mark.asyncio
async def test_file_read_not_found(workspace_dir):
    ctx = _make_context(workspace_dir)
    with pytest.raises(HarnessToolError, match="File not found"):
        await file_read_tool.run({"path": "/nonexistent"}, ctx)


@pytest.mark.asyncio
async def test_file_write(workspace_dir):
    test_file = os.path.join(workspace_dir, "data", "new_file.txt")
    ctx = _make_context(workspace_dir)

    result = await file_write_tool.run(
        {"path": test_file, "content": "hello world"}, ctx
    )

    assert result["path"] == test_file
    assert result["bytesWritten"] == 11
    assert os.path.exists(test_file)
    with open(test_file) as f:
        assert f.read() == "hello world"


@pytest.mark.asyncio
async def test_file_write_creates_parent_dirs(workspace_dir):
    test_file = os.path.join(workspace_dir, "a", "b", "c", "file.txt")
    ctx = _make_context(workspace_dir)

    await file_write_tool.run({"path": test_file, "content": "deep"}, ctx)
    assert os.path.exists(test_file)


@pytest.mark.asyncio
async def test_file_edit(workspace_dir):
    test_file = os.path.join(workspace_dir, "test.txt")
    with open(test_file, "w") as f:
        f.write("hello world")

    ctx = _make_context(workspace_dir)
    result = await file_edit_tool.run(
        {"path": test_file, "oldText": "world", "newText": "python"}, ctx
    )

    assert result["replaced"] is True
    with open(test_file) as f:
        assert f.read() == "hello python"


@pytest.mark.asyncio
async def test_file_edit_text_not_found(workspace_dir):
    test_file = os.path.join(workspace_dir, "test.txt")
    with open(test_file, "w") as f:
        f.write("hello world")

    ctx = _make_context(workspace_dir)
    with pytest.raises(HarnessToolError, match="Could not find"):
        await file_edit_tool.run(
            {"path": test_file, "oldText": "missing", "newText": "x"}, ctx
        )
