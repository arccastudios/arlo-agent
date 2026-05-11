"""Shell command execution with timeout, output limiting, and secret redaction.

Port of vps-runtime/src/shell-executor.ts.
Uses head/tail truncation (40% head + 60% tail) and secret redaction on stdout/stderr.
"""

from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass

from .redaction import redact_sensitive_text


@dataclass
class ShellResult:
    exit_code: int | None
    signal: str | None
    stdout: str
    stderr: str
    duration_ms: int
    timed_out: bool
    truncated: bool


def _truncate_smart(text: str, max_bytes: int) -> tuple[str, bool]:
    """Head/tail truncation preserving error context.

    Keeps 40% from the head (where errors often appear) and 60% from the
    tail (recent output), with an omission marker in between.
    """
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return text, False

    head_bytes = int(max_bytes * 0.4)
    tail_bytes = max_bytes - head_bytes

    head = encoded[:head_bytes].decode("utf-8", errors="replace")
    tail = encoded[-tail_bytes:].decode("utf-8", errors="replace")
    omitted = len(encoded) - max_bytes
    return f"{head}\n...[{omitted} bytes omitted]...\n{tail}", True


async def execute_shell_command(
    command: str,
    timeout_ms: int,
    max_output_bytes: int,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
) -> ShellResult:
    """Execute a bash command with timeout and output limiting."""
    from ..tools.credential_env import SYSTEM_CREDENTIALS

    started_at = time.monotonic()
    merged_env = {**os.environ, **(env or {})}
    # Strip system credentials (LLM provider, CP auth) from subprocess env
    for key in SYSTEM_CREDENTIALS:
        merged_env.pop(key, None)

    proc = await asyncio.create_subprocess_shell(
        f"bash -lc {_shell_quote(command)}",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=cwd,
        env=merged_env,
    )

    timed_out = False
    signal_name: str | None = None

    try:
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            proc.communicate(),
            timeout=max(0.001, timeout_ms / 1000),
        )
    except asyncio.TimeoutError:
        timed_out = True
        try:
            proc.terminate()  # SIGTERM
            try:
                await asyncio.wait_for(proc.wait(), timeout=0.25)
            except asyncio.TimeoutError:
                proc.kill()  # SIGKILL
                await proc.wait()
        except ProcessLookupError:
            pass

        stdout_bytes = b""
        stderr_bytes = b""
        signal_name = "SIGTERM"

    duration_ms = int((time.monotonic() - started_at) * 1000)

    # Decode and truncate
    raw_stdout = stdout_bytes.decode("utf-8", errors="replace") if stdout_bytes else ""
    raw_stderr = stderr_bytes.decode("utf-8", errors="replace") if stderr_bytes else ""

    stdout, stdout_trunc = _truncate_smart(raw_stdout, max_output_bytes)
    stderr, stderr_trunc = _truncate_smart(raw_stderr, max_output_bytes)

    # Redact secrets
    stdout = redact_sensitive_text(stdout)
    stderr = redact_sensitive_text(stderr)

    exit_code: int | None = proc.returncode if not timed_out else None

    return ShellResult(
        exit_code=exit_code,
        signal=signal_name,
        stdout=stdout,
        stderr=stderr,
        duration_ms=duration_ms,
        timed_out=timed_out,
        truncated=stdout_trunc or stderr_trunc,
    )


def _shell_quote(s: str) -> str:
    """Single-quote a string for bash -lc."""
    return "'" + s.replace("'", "'\"'\"'") + "'"
