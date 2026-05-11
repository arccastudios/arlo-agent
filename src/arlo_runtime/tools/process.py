"""process.manage tool — port of tools/process-tool.ts + process-manager.ts."""

from __future__ import annotations

import asyncio
import signal
from datetime import datetime, timezone
from typing import Any

from .registry import HarnessTool, HarnessToolError, ToolContext

MAX_BUFFER_LINES = 200


class _ProcessEntry:
    __slots__ = (
        "process", "label", "command", "started_at",
        "output_buffer", "max_buffer_lines",
    )

    def __init__(
        self,
        process: asyncio.subprocess.Process,
        label: str,
        command: str,
    ) -> None:
        self.process = process
        self.label = label
        self.command = command
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.output_buffer: list[str] = []
        self.max_buffer_lines = MAX_BUFFER_LINES

    def append_line(self, source: str, data: bytes) -> None:
        for line in data.decode("utf-8", errors="replace").split("\n"):
            if line:
                self.output_buffer.append(f"[{source}] {line}")
                if len(self.output_buffer) > self.max_buffer_lines:
                    self.output_buffer.pop(0)

    @property
    def alive(self) -> bool:
        return self.process.returncode is None

    @property
    def exit_code(self) -> int | None:
        return self.process.returncode

    def to_dict(self) -> dict[str, Any]:
        pid = self.process.pid
        return {
            "pid": pid,
            "label": self.label,
            "command": self.command,
            "startedAt": self.started_at,
            "alive": self.alive,
            "exitCode": self.exit_code,
        }


class ProcessManager:
    """Singleton process manager — processes live for the runtime's lifetime."""

    def __init__(self) -> None:
        self._processes: dict[int, _ProcessEntry] = {}

    async def start(
        self, command: str, label: str, cwd: str | None = None
    ) -> dict[str, Any]:
        proc = await asyncio.create_subprocess_shell(
            f"bash -lc '{command}'",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd,
        )

        if proc.pid is None:
            raise RuntimeError("Failed to start process.")

        entry = _ProcessEntry(proc, label, command)
        self._processes[proc.pid] = entry

        # Start background readers
        asyncio.create_task(self._read_stream(entry, proc.stdout, "out"))
        asyncio.create_task(self._read_stream(entry, proc.stderr, "err"))

        return entry.to_dict()

    def list(self) -> list[dict[str, Any]]:
        return [entry.to_dict() for entry in self._processes.values()]

    def poll(self, pid: int, tail: int = 50) -> dict[str, Any]:
        entry = self._processes.get(pid)
        if entry is None:
            raise RuntimeError(f"No process with PID {pid}.")
        lines = entry.output_buffer[-tail:]
        return {
            "lines": lines,
            "alive": entry.alive,
            "exitCode": entry.exit_code,
        }

    def write(self, pid: int, data: str) -> None:
        entry = self._processes.get(pid)
        if entry is None:
            raise RuntimeError(f"No process with PID {pid}.")
        if not entry.alive:
            raise RuntimeError(f"Process {pid} is no longer running.")
        if entry.process.stdin:
            entry.process.stdin.write(data.encode("utf-8"))

    def kill(self, pid: int, sig: str = "SIGTERM") -> bool:
        entry = self._processes.get(pid)
        if entry is None:
            raise RuntimeError(f"No process with PID {pid}.")
        if not entry.alive:
            return False
        sig_num = getattr(signal, sig, signal.SIGTERM)
        entry.process.send_signal(sig_num)
        return True

    def cleanup(self) -> None:
        dead = [pid for pid, e in self._processes.items() if not e.alive]
        for pid in dead:
            del self._processes[pid]

    async def _read_stream(
        self,
        entry: _ProcessEntry,
        stream: asyncio.StreamReader | None,
        source: str,
    ) -> None:
        if stream is None:
            return
        while True:
            line = await stream.readline()
            if not line:
                break
            entry.append_line(source, line)


# Module-level singleton
_manager = ProcessManager()


async def _process_run(
    input: dict[str, Any], context: ToolContext
) -> dict[str, Any]:
    action = input.get("action", "")

    if action == "start":
        command = input.get("command", "")
        label = (input.get("label") or "process").strip()
        if not command or not command.strip():
            raise HarnessToolError(
                "INVALID_INPUT", "command is required for start action."
            )
        result = await _manager.start(command, label, input.get("cwd"))
        return {"status": "started", **result}

    elif action == "list":
        processes = _manager.list()
        _manager.cleanup()
        return {"processes": processes}

    elif action == "poll":
        pid = input.get("pid")
        if not pid:
            raise HarnessToolError(
                "INVALID_INPUT", "pid is required for poll action."
            )
        try:
            result = _manager.poll(int(pid), int(input.get("tail") or 50))
            return {"pid": pid, **result}
        except RuntimeError as exc:
            raise HarnessToolError("NOT_FOUND", str(exc))

    elif action == "write":
        pid = input.get("pid")
        data = input.get("input", "")
        if not pid:
            raise HarnessToolError(
                "INVALID_INPUT", "pid is required for write action."
            )
        if not data:
            raise HarnessToolError(
                "INVALID_INPUT", "input is required for write action."
            )
        try:
            _manager.write(int(pid), data)
            return {"status": "written", "pid": pid}
        except RuntimeError as exc:
            raise HarnessToolError("PROCESS_ERROR", str(exc))

    elif action == "kill":
        pid = input.get("pid")
        if not pid:
            raise HarnessToolError(
                "INVALID_INPUT", "pid is required for kill action."
            )
        try:
            sig = input.get("signal", "SIGTERM")
            killed = _manager.kill(int(pid), sig)
            return {"status": "killed" if killed else "already_dead", "pid": pid}
        except RuntimeError as exc:
            raise HarnessToolError("NOT_FOUND", str(exc))

    else:
        raise HarnessToolError("INVALID_INPUT", f'Unknown action "{action}".')


process_tool = HarnessTool(
    id="process.manage",
    description=(
        "Manage background processes. Use this to start long-running commands "
        "(servers, watchers, builds), check their output, and stop them when "
        "done. For quick one-shot commands, use bash.exec instead."
    ),
    parameters={
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["start", "list", "poll", "write", "kill"],
                "description": (
                    "start = launch background process. list = show all processes. "
                    "poll = read recent output. write = send input. "
                    "kill = stop process."
                ),
            },
            "command": {
                "type": "string",
                "description": "Shell command to run (for start action).",
            },
            "label": {
                "type": "string",
                "description": (
                    'Short label for the process, e.g. "dev-server" '
                    "(for start action)."
                ),
            },
            "cwd": {
                "type": "string",
                "description": "Working directory (for start action).",
            },
            "pid": {
                "type": "number",
                "description": "Process ID (for poll, write, kill actions).",
            },
            "tail": {
                "type": "number",
                "description": (
                    "Number of recent output lines to return "
                    "(for poll action, default 50)."
                ),
            },
            "input": {
                "type": "string",
                "description": (
                    "Text to write to process stdin (for write action)."
                ),
            },
            "signal": {
                "type": "string",
                "enum": ["SIGTERM", "SIGKILL", "SIGINT"],
                "description": (
                    "Signal to send (for kill action, default SIGTERM)."
                ),
            },
        },
        "required": ["action"],
    },
    run=_process_run,
)
