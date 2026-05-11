"""Secret redaction for shell output and tool results.

Scans text for credential patterns and replaces them with [REDACTED].
Also supports runtime-registered secrets for exact-match redaction of injected
credentials that may not match known prefix patterns.
"""

from __future__ import annotations

import re

_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # AWS access keys
    (re.compile(r"AKIA[0-9A-Z]{16}"), "[REDACTED:AWS_KEY]"),
    # AWS secret keys (40 hex-ish chars after known prefixes)
    (
        re.compile(
            r"(?:aws_secret_access_key|AWS_SECRET_ACCESS_KEY)\s*[=:]\s*\S{20,}"
        ),
        "[REDACTED:AWS_SECRET]",
    ),
    # Stripe live/test keys
    (re.compile(r"sk_live_[0-9a-zA-Z]{20,}"), "[REDACTED:STRIPE_KEY]"),
    (re.compile(r"sk_test_[0-9a-zA-Z]{20,}"), "[REDACTED:STRIPE_KEY]"),
    (re.compile(r"pk_live_[0-9a-zA-Z]{20,}"), "[REDACTED:STRIPE_KEY]"),
    (re.compile(r"pk_test_[0-9a-zA-Z]{20,}"), "[REDACTED:STRIPE_KEY]"),
    # GitHub tokens
    (re.compile(r"ghp_[0-9a-zA-Z]{36,}"), "[REDACTED:GITHUB_TOKEN]"),
    (re.compile(r"gho_[0-9a-zA-Z]{36,}"), "[REDACTED:GITHUB_TOKEN]"),
    (re.compile(r"ghu_[0-9a-zA-Z]{36,}"), "[REDACTED:GITHUB_TOKEN]"),
    (re.compile(r"ghs_[0-9a-zA-Z]{36,}"), "[REDACTED:GITHUB_TOKEN]"),
    # Generic sk-... API keys (OpenAI, Anthropic, etc.)
    (re.compile(r"sk-[0-9a-zA-Z_-]{20,}"), "[REDACTED:API_KEY]"),
    # npm tokens
    (re.compile(r"npm_[0-9a-zA-Z]{36,}"), "[REDACTED:NPM_TOKEN]"),
    # PyPI tokens
    (re.compile(r"pypi-[0-9a-zA-Z_-]{50,}"), "[REDACTED:PYPI_TOKEN]"),
    # Private key blocks
    (
        re.compile(
            r"-----BEGIN\s+(?:RSA\s+|EC\s+|DSA\s+|OPENSSH\s+)?PRIVATE\s+KEY-----"
            r"[\s\S]*?"
            r"-----END\s+(?:RSA\s+|EC\s+|DSA\s+|OPENSSH\s+)?PRIVATE\s+KEY-----"
        ),
        "[REDACTED:PRIVATE_KEY]",
    ),
    # Generic bearer tokens in headers
    (
        re.compile(r"(?:Authorization|authorization)\s*:\s*Bearer\s+\S{20,}"),
        "[REDACTED:BEARER_TOKEN]",
    ),
]


# Runtime-registered secrets for exact-match redaction
_REGISTERED_SECRETS: set[str] = set()


def register_secrets(values: object) -> None:
    """Register credential values for exact-match redaction in shell output.

    Catches non-standard tokens that don't match known prefix patterns.
    Only registers values >= 8 chars to avoid false positives.
    """
    for v in values:  # type: ignore[union-attr]
        if isinstance(v, str) and len(v) >= 8:
            _REGISTERED_SECRETS.add(v)


def redact_sensitive_text(text: str) -> str:
    """Replace known credential patterns with [REDACTED] markers."""
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    # Exact-match redaction for runtime-registered secrets
    for secret in _REGISTERED_SECRETS:
        if secret in text:
            text = text.replace(secret, "[REDACTED:CREDENTIAL]")
    return text
