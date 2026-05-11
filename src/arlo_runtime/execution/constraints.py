"""Constraint validation — port of vps-runtime/src/constraints.ts.

All regex patterns are exact ports of the TS runtime.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from ..types import JobConstraints

ConstraintViolationCode = Literal[
    "TOOL_DENIED",
    "TOOL_NOT_ALLOWLISTED",
    "NETWORK_DISABLED",
    "FILE_WRITE_DISABLED",
    "BROWSER_DISABLED",
    "SANDBOX_REQUIRED",
    "DANGEROUS_COMMAND",
]


@dataclass
class ConstraintViolation:
    code: ConstraintViolationCode
    message: str


# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------

NETWORK_PATTERN = re.compile(
    r"\b(curl|wget|nc|netcat|ssh|scp|sftp|ftp|ping|telnet|nmap|dig|nslookup)\b"
    r"|https?://",
    re.IGNORECASE,
)

FILE_WRITE_PATTERN = re.compile(
    r"(^|[\s;|&])(touch|mkdir|rmdir|rm|mv|cp|install|tee)\b"
    r"|(^|[\s])sed\s+-i\b"
    r"|>>?"
    r"|(^|[\s])cat\s+[^|;]*>",
    re.IGNORECASE,
)

BROWSER_PATTERN = re.compile(
    r"\b(playwright|puppeteer|chromium|google-chrome|open)\b|https?://",
    re.IGNORECASE,
)

SANDBOX_ESCAPE_PATTERN = re.compile(
    r"\b(sudo|su|mount|chmod\s+777)\b",
    re.IGNORECASE,
)

# Always-on dangerous command patterns
_DANGEROUS_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"rm\s+(-[^\s]*\s+)*-[^\s]*r[^\s]*\s+\/(\s|$|;|\|)"),
        "recursive delete of root filesystem",
    ),
    (
        re.compile(r"rm\s+(-[^\s]*\s+)*-[^\s]*r[^\s]*\s+\/\*"),
        "recursive delete of root contents",
    ),
    (
        re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"),
        "fork bomb",
    ),
    (
        re.compile(r">\s*\/dev\/[sv]d[a-z]"),
        "raw disk overwrite",
    ),
    (
        re.compile(r"dd\s+.*if=\/dev\/zero\s+.*of=\/dev\/"),
        "disk zero via dd",
    ),
    (
        re.compile(r"mkfs\b"),
        "filesystem format",
    ),
    (
        re.compile(r"\bshutdown\b|\breboot\b|\bhalt\b|\bpoweroff\b"),
        "machine shutdown/reboot",
    ),
    (
        re.compile(r"chmod\s+(-[^\s]*\s+)*[0-7]*7[0-7]*\s+\/(\s|$|;|\|)"),
        "permission nuke on root",
    ),
    (
        re.compile(r">\s*\/dev\/null\s*2>&1\s*<\s*\/dev\/null\s*&"),
        "background process hiding pattern",
    ),
]


def _check_dangerous(command: str) -> ConstraintViolation | None:
    for pattern, description in _DANGEROUS_PATTERNS:
        if pattern.search(command):
            return ConstraintViolation(
                code="DANGEROUS_COMMAND",
                message=(
                    f"Blocked: {description}. "
                    "This command could destroy the system. "
                    "Rephrase with a safer approach."
                ),
            )
    return None


def validate_execution_constraints(
    command: str,
    constraints: JobConstraints,
) -> ConstraintViolation | None:
    """Check a command against job constraints. Returns violation or None."""
    # Always-on dangerous check
    dangerous = _check_dangerous(command)
    if dangerous:
        return dangerous

    tool_id = "bash.exec"

    if constraints.tool_denylist and tool_id in constraints.tool_denylist:
        return ConstraintViolation(
            code="TOOL_DENIED",
            message=f"Tool {tool_id} is denylisted for this job.",
        )

    if constraints.tool_allowlist and len(constraints.tool_allowlist) > 0:
        if tool_id not in constraints.tool_allowlist:
            return ConstraintViolation(
                code="TOOL_NOT_ALLOWLISTED",
                message=f"Tool {tool_id} is not in the job allowlist.",
            )

    if not constraints.allow_network and NETWORK_PATTERN.search(command):
        return ConstraintViolation(
            code="NETWORK_DISABLED",
            message="Network access is disabled by job constraints.",
        )

    if not constraints.allow_file_write and FILE_WRITE_PATTERN.search(command):
        return ConstraintViolation(
            code="FILE_WRITE_DISABLED",
            message="File writes are disabled by job constraints.",
        )

    if not constraints.allow_browser_navigation and BROWSER_PATTERN.search(command):
        return ConstraintViolation(
            code="BROWSER_DISABLED",
            message="Browser navigation is disabled by job constraints.",
        )

    if constraints.sandboxed and SANDBOX_ESCAPE_PATTERN.search(command):
        return ConstraintViolation(
            code="SANDBOX_REQUIRED",
            message="Command violates sandbox guard rails.",
        )

    return None
