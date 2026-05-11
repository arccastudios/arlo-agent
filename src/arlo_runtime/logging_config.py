"""Structured JSON logging for container-native deployment.

Outputs one JSON object per line to stdout, parseable by Grafana Alloy/Loki.
No external dependencies — uses stdlib logging only.

Usage:
    configure_logging(runtime_id="arlo-agent-local")

Loki queries:
    {job="arlo-agent"} | json | level="error"
    {job="arlo-agent"} | json | run_id="abc123"
    {job="arlo-agent"} | json | msg=~"executor.*"
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any


class ArloJSONFormatter(logging.Formatter):
    """Emit each log record as a single-line JSON object.

    Standard fields: ts, level, logger, msg, runtime_id.
    Extra fields passed via ``extra={...}`` are promoted to top-level keys.
    """

    # LogRecord built-in attributes to exclude from extra promotion
    _SKIP_ATTRS = frozenset({
        # Standard logging.LogRecord
        "args", "created", "exc_info", "exc_text", "filename", "funcName",
        "levelname", "levelno", "lineno", "message", "module", "msecs", "msg",
        "name", "pathname", "process", "processName", "relativeCreated",
        "stack_info", "thread", "threadName", "taskName",
        # Uvicorn internals
        "color_message", "scope", "asgi",
    })

    def __init__(self, runtime_id: str = "") -> None:
        super().__init__()
        self.runtime_id = runtime_id

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "ts": (
                time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created))
                + f".{int(record.msecs):03d}Z"
            ),
            "level": record.levelname.lower(),
            "logger": record.name,
            "msg": record.getMessage(),
        }

        if self.runtime_id:
            entry["runtime_id"] = self.runtime_id

        # Promote extra fields (anything not in the standard set)
        for key, value in record.__dict__.items():
            if key in self._SKIP_ATTRS or key.startswith("_"):
                continue
            entry[key] = value

        if record.exc_info and record.exc_info[1]:
            entry["exc"] = self.formatException(record.exc_info)

        return json.dumps(entry, default=str)


def configure_logging(
    runtime_id: str = "",
    level: int = logging.INFO,
) -> None:
    """Replace all root handlers with a single JSON-to-stdout handler."""
    root = logging.getLogger()
    root.setLevel(level)

    # Remove any existing handlers
    root.handlers.clear()

    handler = logging.StreamHandler()
    handler.setFormatter(ArloJSONFormatter(runtime_id=runtime_id))
    root.addHandler(handler)

    # Suppress noisy third-party loggers
    for name in ("httpx", "httpcore", "urllib3", "asyncio", "watchfiles"):
        logging.getLogger(name).setLevel(logging.WARNING)
