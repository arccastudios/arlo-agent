"""Tests for the shell executor."""

import pytest

from arlo_runtime.execution.shell import execute_shell_command


@pytest.mark.asyncio
async def test_basic_command():
    result = await execute_shell_command(
        'echo "hello world"',
        timeout_ms=5000,
        max_output_bytes=32768,
    )
    assert result.exit_code == 0
    assert "hello world" in result.stdout
    assert result.timed_out is False
    assert result.truncated is False


@pytest.mark.asyncio
async def test_stderr_capture():
    result = await execute_shell_command(
        'echo "error" >&2',
        timeout_ms=5000,
        max_output_bytes=32768,
    )
    assert "error" in result.stderr


@pytest.mark.asyncio
async def test_nonzero_exit_code():
    result = await execute_shell_command(
        "exit 42",
        timeout_ms=5000,
        max_output_bytes=32768,
    )
    assert result.exit_code == 42
    assert result.timed_out is False


@pytest.mark.asyncio
async def test_timeout():
    result = await execute_shell_command(
        "sleep 10",
        timeout_ms=200,
        max_output_bytes=32768,
    )
    assert result.timed_out is True


@pytest.mark.asyncio
async def test_output_truncation():
    # Generate output larger than max
    result = await execute_shell_command(
        'printf "%0.sx" $(seq 1 10000)',
        timeout_ms=10000,
        max_output_bytes=500,
    )
    assert result.truncated is True
    assert "bytes omitted" in result.stdout


@pytest.mark.asyncio
async def test_secret_redaction():
    result = await execute_shell_command(
        'echo "key=AKIAIOSFODNN7EXAMPLE"',
        timeout_ms=5000,
        max_output_bytes=32768,
    )
    assert "AKIAIOSFODNN7EXAMPLE" not in result.stdout
    assert "[REDACTED:AWS_KEY]" in result.stdout


@pytest.mark.asyncio
async def test_duration_tracked():
    result = await execute_shell_command(
        "sleep 0.1",
        timeout_ms=5000,
        max_output_bytes=32768,
    )
    assert result.duration_ms >= 50
