"""Credential environment injection — fetch credentials at task start, expose via env vars.

Tools read credentials from env vars internally.
The LLM only sees {"available": true, "env_var": "GITHUB_TOKEN"} and uses
$GITHUB_TOKEN in bash commands. Values flow through the runtime, never through
the conversation.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

import httpx

from ..config import RuntimeConfig

logger = logging.getLogger("arlo_runtime")

# ── Service → env var mapping ────────────────────────────────────────────────

SERVICE_ENV_MAP: dict[str, str] = {
    "github": "GITHUB_TOKEN",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "brave_search": "BRAVE_SEARCH_API_KEY",
    "slack": "SLACK_TOKEN",
    "notion": "NOTION_API_KEY",
    "linear": "LINEAR_API_KEY",
    "stripe": "STRIPE_API_KEY",
    "sendgrid": "SENDGRID_API_KEY",
    "twilio": "TWILIO_API_KEY",
}


def service_to_env_var(service: str) -> str:
    """Map a service name to its canonical env var name."""
    return SERVICE_ENV_MAP.get(service, f"{service.upper().replace('-', '_')}_API_KEY")


# ── System credentials — runtime infrastructure keys ─────────────────────────
#
# VPS env vars that must NEVER leak into subprocess env. These power the
# runtime process itself (CP authentication), not the agent's tools.
#
# LLM provider keys (ANTHROPIC_API_KEY, OPENAI_API_KEY) are NOT in this set
# because they are injected per-task via the dispatch payload, never stored
# in VPS env vars. This keeps VPS instances stateless and allows CP to
# rotate keys or switch providers without redeploying.
#
# User credentials (from vault) are the opposite: per-user, per-task,
# injected into subprocess env via credential_env.
#
# For multi-VPS scale this set stays small and stable. New user integrations
# go through the vault, never through VPS deploy-time env.

SYSTEM_CREDENTIALS: set[str] = {
    # CP authentication — runtime ↔ control plane trust (validates incoming
    # dispatches, authenticates callbacks). Required at boot, not per-task.
    "ARLO_INTERNAL_CALLBACK_TOKEN",
}


# ── Fetch credentials from CP ───────────────────────────────────────────────

async def fetch_credential_env(
    config: RuntimeConfig,
    run_id: str | None,
) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    """Fetch all credentials from CP and build env var maps.

    Returns:
        (credential_env, credential_map) where:
        - credential_env: env_var → value (for subprocess injection)
        - credential_map: service → {env_var, is_platform} (for credentials.get responses)

    Returns empty dicts on failure (best-effort).
    """
    credential_env: dict[str, str] = {}
    credential_map: dict[str, dict[str, Any]] = {}

    headers: dict[str, str] = {
        "x-arlo-internal-token": config.internal_callback_token,
    }
    if run_id:
        headers["x-arlo-run-id"] = run_id

    # #54 fix: retry on 5xx and transport errors (3 attempts, 0.5s/1s backoff).
    # Background runs lose all credentials on a single CP blip without this.
    # Client is created once so all retry attempts reuse the same connection pool.
    async with httpx.AsyncClient(timeout=10.0) as client:
        last_err: Exception | None = None
        for attempt in range(1, 4):
            try:
                resp = await client.get(
                    f"{config.control_plane_base_url}/internal/credentials/values",
                    headers=headers,
                )

                if resp.status_code < 500:
                    if resp.status_code != 200:
                        # 4xx — permanent, don't retry
                        # #70 fix: log status code only — response body may contain credential values
                        logger.warning("Failed to fetch credentials: HTTP %d", resp.status_code)
                        return credential_env, credential_map

                    credentials = resp.json()
                    for cred in credentials:
                        service = cred.get("service", "")
                        value = cred.get("value", "")
                        if service and value:
                            env_var = service_to_env_var(service)
                            credential_env[env_var] = value
                            credential_map[service] = {
                                "env_var": env_var,
                                "is_platform": bool(cred.get("is_platform", False)),
                            }

                    logger.info(
                        "Loaded %d credential(s) into env: %s",
                        len(credential_env),
                        list(credential_map.keys()),
                    )
                    return credential_env, credential_map

                # 5xx — transient, retry
                last_err = RuntimeError(f"Credential fetch server error: HTTP {resp.status_code}")

            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                last_err = exc

            if attempt < 3:
                logger.warning(
                    "Credential fetch attempt %d/3 failed, retrying in %.1fs: %s",
                    attempt, attempt * 0.5, last_err,
                )
                await asyncio.sleep(attempt * 0.5)

        logger.warning("Failed to fetch credential env after 3 attempts (best-effort): %s", last_err)

    return credential_env, credential_map


# ── Build subprocess env ─────────────────────────────────────────────────────

def build_bash_env(
    credential_env: dict[str, str],
    agent_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build env dict for subprocess: os.environ + credentials - blocklist.

    Agent-provided env can override credential values.
    """
    merged = {**os.environ, **credential_env, **(agent_env or {})}

    # Strip provider keys from subprocess env
    for key in SYSTEM_CREDENTIALS:
        merged.pop(key, None)

    return merged
