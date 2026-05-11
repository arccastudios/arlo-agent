"""bash.exec tool — port of harness-tools.ts createBashTool."""

from __future__ import annotations

from typing import Any, Awaitable, Callable

from ..execution.constraints import validate_execution_constraints
from ..execution.shell import ShellResult, execute_shell_command
from ..types import JobConstraints
from .credential_env import build_bash_env
from .registry import HarnessTool, HarnessToolError, ToolContext

ShellExecutor = Callable[
    [str, int, int, str | None, dict[str, str] | None],
    Awaitable[ShellResult],
]


def create_bash_tool(
    executor: ShellExecutor | None = None,
) -> HarnessTool:
    """Create the bash.exec tool with an optional custom executor."""
    _executor = executor or execute_shell_command

    def _policy(input: dict[str, Any], constraints: JobConstraints) -> None:
        command = input.get("command", "")
        if command:
            violation = validate_execution_constraints(command, constraints)
            if violation:
                raise HarnessToolError(violation.code, violation.message)

    async def _run(
        input: dict[str, Any], context: ToolContext
    ) -> dict[str, Any]:
        command = input.get("command", "")
        cwd = input.get("cwd")
        env = build_bash_env(context.credential_env, input.get("env"))

        result = await _executor(
            command,
            context.timeout_ms,
            context.config.max_output_bytes,
            cwd,
            env,
        )

        if result.timed_out:
            raise HarnessToolError(
                "COMMAND_TIMEOUT",
                f"Command timed out after {context.timeout_ms}ms.",
                {
                    "timeoutMs": context.timeout_ms,
                    "durationMs": result.duration_ms,
                },
            )

        return {
            "command": command,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "exitCode": result.exit_code,
            "signal": result.signal,
            "durationMs": result.duration_ms,
            "truncated": result.truncated,
        }

    return HarnessTool(
        id="bash.exec",
        description="Execute a bash command and return stdout/stderr/exitCode.",
        parameters={
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The bash command to execute.",
                },
                "cwd": {
                    "type": "string",
                    "description": "Working directory to run the command in.",
                },
                "env": {
                    "type": "object",
                    "description": "Additional environment variables to set.",
                },
            },
            "required": ["command"],
        },
        run=_run,
        policy=_policy,
    )
