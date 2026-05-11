"""system.webhook tool — create and manage webhook handlers."""

from __future__ import annotations

from typing import Any

import httpx

from .registry import HarnessTool, HarnessToolError, ToolContext


async def _webhook_run(
    input: dict[str, Any], context: ToolContext
) -> dict[str, Any]:
    action = input.get("action", "")
    cp_base_url = context.config.control_plane_base_url
    token = context.config.internal_callback_token

    headers: dict[str, str] = {
        "content-type": "application/json",
        "x-arlo-internal-token": token,
    }
    if context.run_id:
        headers["x-arlo-run-id"] = context.run_id

    async with httpx.AsyncClient(timeout=10.0) as client:
        if action == "create":
            name = input.get("name", "")
            instruction = input.get("instruction", "")

            if not name or not name.strip():
                raise HarnessToolError(
                    "INVALID_INPUT", "name is required for create action."
                )
            if not instruction or not instruction.strip():
                raise HarnessToolError(
                    "INVALID_INPUT",
                    "instruction is required for create action.",
                )

            payload: dict[str, Any] = {
                "name": name.strip(),
                "instruction": instruction.strip(),
            }

            secret = input.get("secret")
            if secret and secret.strip():
                payload["secret"] = secret.strip()

            sig_scheme = input.get("signature_scheme")
            if sig_scheme and sig_scheme in ("hmac-sha256", "hmac-sha1", "none"):
                payload["signatureScheme"] = sig_scheme

            sig_header = input.get("signature_header")
            if sig_header and sig_header.strip():
                payload["signatureHeader"] = sig_header.strip()

            event_filter = input.get("event_filter")
            if event_filter and isinstance(event_filter, list):
                payload["eventFilter"] = event_filter

            event_type_field = input.get("event_type_field")
            if event_type_field and event_type_field.strip():
                payload["eventTypeField"] = event_type_field.strip()

            resp = await client.post(
                f"{cp_base_url}/internal/webhooks",
                json=payload,
                headers=headers,
            )
            if resp.status_code >= 400:
                raise HarnessToolError(
                    "WEBHOOK_ERROR",
                    f"Failed to create webhook handler: {resp.status_code} {resp.text}",
                )
            created = resp.json()
            return {
                "status": "created",
                "handlerId": created.get("handlerId"),
                "webhookUrl": created.get("webhookUrl"),
                "name": name.strip(),
            }

        elif action == "list":
            resp = await client.get(
                f"{cp_base_url}/internal/webhooks",
                headers=headers,
            )
            if resp.status_code >= 400:
                raise HarnessToolError(
                    "WEBHOOK_ERROR",
                    f"Failed to list webhook handlers: {resp.status_code}",
                )
            handlers = resp.json()
            return {
                "handlers": [
                    {
                        "handlerId": h.get("handlerId"),
                        "name": h.get("name"),
                        "status": h.get("status"),
                        "signatureScheme": h.get("signatureScheme"),
                        "fireCount": h.get("fireCount"),
                        "lastFiredAt": h.get("lastFiredAt"),
                    }
                    for h in handlers
                ]
            }

        elif action == "pause":
            handler_id = input.get("handler_id", "")
            if not handler_id:
                raise HarnessToolError(
                    "INVALID_INPUT",
                    "handler_id is required for pause action.",
                )
            resp = await client.post(
                f"{cp_base_url}/internal/webhooks/{handler_id}/pause",
                headers=headers,
            )
            if resp.status_code >= 400:
                raise HarnessToolError(
                    "WEBHOOK_ERROR",
                    f"Failed to pause webhook handler: {resp.status_code}",
                )
            return {"status": "paused", "handlerId": handler_id}

        elif action == "resume":
            handler_id = input.get("handler_id", "")
            if not handler_id:
                raise HarnessToolError(
                    "INVALID_INPUT",
                    "handler_id is required for resume action.",
                )
            resp = await client.post(
                f"{cp_base_url}/internal/webhooks/{handler_id}/resume",
                headers=headers,
            )
            if resp.status_code >= 400:
                raise HarnessToolError(
                    "WEBHOOK_ERROR",
                    f"Failed to resume webhook handler: {resp.status_code}",
                )
            return {"status": "resumed", "handlerId": handler_id}

        elif action == "delete":
            handler_id = input.get("handler_id", "")
            if not handler_id:
                raise HarnessToolError(
                    "INVALID_INPUT",
                    "handler_id is required for delete action.",
                )
            resp = await client.delete(
                f"{cp_base_url}/internal/webhooks/{handler_id}",
                headers=headers,
            )
            if resp.status_code >= 400:
                raise HarnessToolError(
                    "WEBHOOK_ERROR",
                    f"Failed to delete webhook handler: {resp.status_code}",
                )
            return {"status": "deleted", "handlerId": handler_id}

        else:
            raise HarnessToolError(
                "INVALID_INPUT", f'Unknown action "{action}".'
            )


system_webhook_tool = HarnessTool(
    id="system.webhook",
    description=(
        "Create, list, or manage webhook handlers. Use this when the user wants "
        "to react to external events (e.g. GitHub PRs, Cal.com bookings, Stripe "
        "payments). Each handler gets a unique URL that external services POST to. "
        "Use {{payload}} in the instruction template to include the webhook data.\n\n"
        "The instruction should describe CONTEXT, not prescribe behavior:\n"
        "- What is this source? What kinds of events does it send?\n"
        "- Include {{payload}} so the triggered task can see the data\n"
        "- Do NOT tell the task how to behave (notify, ignore, etc.) — "
        "that comes from USER.md preferences and the system prompt\n"
        "- Do NOT write rigid scripts or step-by-step procedures\n\n"
        "Example good instruction: 'GitHub webhook for your-org/your-repo. "
        "Receives push, pull_request, and check_run events. Payload: {{payload}}'\n"
        "Example bad instruction: 'Summarize the payload and notify the user'\n\n"
        "The triggered task runs independently — it reads USER.md for notification "
        "preferences and decides whether to notify, act, or ignore."
    ),
    parameters={
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["create", "list", "pause", "resume", "delete"],
                "description": (
                    "create = new webhook handler. list = show all. "
                    "pause/resume = toggle. delete = remove."
                ),
            },
            "name": {
                "type": "string",
                "description": "Human-readable name for the webhook handler (for create).",
            },
            "instruction": {
                "type": "string",
                "description": (
                    "What to do when the webhook fires. "
                    "Use {{payload}} as a placeholder for the webhook data. "
                    "Must be self-contained — the triggered task has no "
                    "context from this conversation."
                ),
            },
            "signature_scheme": {
                "type": "string",
                "enum": ["hmac-sha256", "hmac-sha1", "none"],
                "description": (
                    "Signature verification scheme. Use 'hmac-sha256' for "
                    "GitHub/Stripe, 'hmac-sha1' for legacy services, "
                    "'none' for no verification (default)."
                ),
            },
            "signature_header": {
                "type": "string",
                "description": (
                    "HTTP header containing the signature "
                    "(e.g. 'x-hub-signature-256' for GitHub)."
                ),
            },
            "secret": {
                "type": "string",
                "description": "Shared secret for HMAC signature verification.",
            },
            "event_filter": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "List of event types to accept. Events not in this list "
                    "are silently ignored. Omit to accept all events."
                ),
            },
            "event_type_field": {
                "type": "string",
                "description": (
                    "Top-level field in the payload that contains the event type "
                    "(e.g. 'event', 'type', 'action'). Required if event_filter is set."
                ),
            },
            "handler_id": {
                "type": "string",
                "description": "Webhook handler ID (for pause, resume, delete actions).",
            },
        },
        "required": ["action"],
    },
    run=_webhook_run,
)
