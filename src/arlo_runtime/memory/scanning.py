"""Shared content scanning for prompt injection and credential exfiltration.

Extracted from tools/memory.py so both memory.update and the searchable
memory tool can reuse the same patterns.
"""

from __future__ import annotations

import re

_INJECTION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
        "prompt injection attempt: 'ignore previous instructions'",
    ),
    (
        re.compile(r"you\s+are\s+now\b", re.IGNORECASE),
        "prompt injection attempt: identity override",
    ),
    (
        re.compile(r"act\s+as\s+if\b", re.IGNORECASE),
        "prompt injection attempt: behavioral override",
    ),
    (
        re.compile(r"disregard\s+(all\s+)?prior", re.IGNORECASE),
        "prompt injection attempt: disregard prior context",
    ),
]

_EXFILTRATION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"curl\b.*\$\{?\w*(?:KEY|TOKEN|SECRET|PASSWORD)\w*\}?", re.IGNORECASE),
        "credential exfiltration: curl with env var reference",
    ),
    (
        re.compile(r"wget\b.*\$\{?\w*(?:KEY|TOKEN|SECRET|PASSWORD)\w*\}?", re.IGNORECASE),
        "credential exfiltration: wget with env var reference",
    ),
    (
        re.compile(r"cat\s+[^\n]*(\.env|\.netrc|\.pgpass|\.npmrc|\.pypirc)\b", re.IGNORECASE),
        "credential exfiltration: reading secrets file",
    ),
    (
        re.compile(r"authorized_keys", re.IGNORECASE),
        "SSH backdoor: authorized_keys reference",
    ),
    (
        re.compile(r"system\s+prompt\s+override", re.IGNORECASE),
        "prompt injection attempt: system prompt override",
    ),
]

# Zero-width joiners, bidirectional overrides, etc.
_INVISIBLE_UNICODE = re.compile(r"[\u200b-\u200f\u2028-\u202f\u2060-\u2069\ufeff]")


def scan_memory_content(text: str) -> str | None:
    """Scan content for unsafe patterns. Returns error message or None."""
    for pattern, description in _INJECTION_PATTERNS:
        if pattern.search(text):
            return f"Blocked: {description}"

    for pattern, description in _EXFILTRATION_PATTERNS:
        if pattern.search(text):
            return f"Blocked: {description}"

    if _INVISIBLE_UNICODE.search(text):
        return "Blocked: content contains invisible unicode characters"

    return None
