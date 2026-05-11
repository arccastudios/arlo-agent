"""system.notify tool — send out-of-band notifications to the user."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx

from .registry import HarnessTool, HarnessToolError, ToolContext

logger = logging.getLogger("arlo_runtime")


_MAX_BODY_CHARS = 2_000


async def _notify_run(
    input: dict[str, Any], context: ToolContext
) -> dict[str, Any]:
    body = input.get("body", "")
    if not body or not body.strip():
        raise HarnessToolError(
            "INVALID_INPUT", "body is required for notifications."
        )

    # #56 fix: cap body to prevent runaway agents filling the DB and downstream channels
    body = body.strip()
    if len(body) > _MAX_BODY_CHARS:
        body = body[:_MAX_BODY_CHARS - 3] + "..."

    cp_base_url = context.config.control_plane_base_url
    token = context.config.internal_callback_token

    headers: dict[str, str] = {
        "content-type": "application/json",
        "x-arlo-internal-token": token,
    }
    if context.run_id:
        headers["x-arlo-run-id"] = context.run_id

    payload: dict[str, Any] = {
        "body": body.strip(),
    }

    title = input.get("title")
    if title and title.strip():
        payload["title"] = title.strip()

    priority = input.get("priority")
    if priority and priority in ("low", "normal", "high"):
        payload["priority"] = priority

    if context.run_id:
        payload["sourceRunId"] = context.run_id
    if context.conversation_id:
        payload["sourceConversationId"] = context.conversation_id

    # #56 fix: retry on 5xx and transport errors — for background runs system.notify
    # is the sole output channel, so failure must be retried and then escalated.
    last_err: Exception | None = None
    async with httpx.AsyncClient(timeout=10.0) as client:
        for attempt in range(1, 4):
            try:
                resp = await client.post(
                    f"{cp_base_url}/internal/notifications",
                    json=payload,
                    headers=headers,
                )
                if resp.status_code < 500:
                    if resp.status_code >= 400:
                        raise HarnessToolError(
                            "NOTIFY_ERROR",
                            f"Failed to send notification: {resp.status_code} {resp.text}",
                        )
                    result = resp.json()
                    return {
                        "status": "accepted",
                        "notificationId": result.get("notificationId"),
                    }
                last_err = RuntimeError(f"Notification server error: {resp.status_code}")
            except HarnessToolError:
                raise
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                last_err = exc

            if attempt < 3:
                logger.warning(
                    "system.notify attempt %d/3 failed, retrying in %.1fs: %s",
                    attempt, attempt * 0.5, last_err,
                )
                await asyncio.sleep(attempt * 0.5)

    # All retries exhausted — escalate so the run surfaces as failed rather than
    # silently completing with no user-visible output.
    logger.error("system.notify failed after 3 attempts: %s", last_err)
    if context.run_id:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                await client.post(
                    f"{cp_base_url}/internal/runs/{context.run_id}/failed",
                    json={"error": f"system.notify failed: {last_err}", "retryable": False},
                    headers=headers,
                )
        except Exception:
            logger.warning("Failed to escalate notify failure to /failed", exc_info=True)
    raise HarnessToolError("NOTIFY_ERROR", f"Failed to send notification after 3 attempts: {last_err}")


system_notify_tool = HarnessTool(
    id="system.notify",
    description=(
        "Send a notification to the user outside the current conversation. "
        "Use this when you need to alert the user about something important, "
        "deliver a result from a background task, or send a proactive message. "
        "The notification is delivered via the user's connected channels (e.g. Discord DM)."
    ),
    parameters={
        "type": "object",
        "properties": {
            "title": {
                "type": "string",
                "description": "Short title for the notification (optional).",
            },
            "body": {
                "type": "string",
                "description": "The notification message body.",
            },
            "priority": {
                "type": "string",
                "enum": ["low", "normal", "high"],
                "description": (
                    "Notification priority. 'high' marks it as urgent. "
                    "Defaults to 'normal'."
                ),
            },
        },
        "required": ["body"],
    },
    run=_notify_run,
)
