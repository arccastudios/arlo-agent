"""system.schedule tool — timezone-aware scheduling."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from .registry import HarnessTool, HarnessToolError, ToolContext


def _parse_duration(value: str) -> timedelta | None:
    """Parse a human duration like '10m', '2h', '1d', '1h30m' into a timedelta."""
    pattern = re.compile(
        r"^(?:(\d+)d)?(?:(\d+)h)?(?:(\d+)m)?$", re.IGNORECASE
    )
    match = pattern.match(value.strip())
    if not match:
        return None
    days = int(match.group(1) or 0)
    hours = int(match.group(2) or 0)
    minutes = int(match.group(3) or 0)
    if days == 0 and hours == 0 and minutes == 0:
        return None
    return timedelta(days=days, hours=hours, minutes=minutes)


def _parse_at(value: str, tz: str | None = None) -> str:
    """Parse an 'at' value (duration or ISO/local timestamp) into an absolute UTC ISO string.

    If a timezone is provided, naive timestamps are interpreted in that timezone
    and converted to UTC. Durations are always relative to now (timezone-independent).
    Rejects times that are already in the past.
    """
    now = datetime.now(timezone.utc)
    target: datetime | None = None

    # Try duration first (timezone-independent)
    delta = _parse_duration(value)
    if delta is not None:
        target = now + delta
    else:
        # Try ISO timestamp
        try:
            normalized = value.replace("Z", "+00:00") if value.endswith("Z") else value
            parsed = datetime.fromisoformat(normalized)
            if parsed.tzinfo is None:
                # Naive timestamp — interpret in the provided timezone or UTC
                if tz:
                    try:
                        parsed = parsed.replace(tzinfo=ZoneInfo(tz))
                    except (KeyError, Exception):
                        parsed = parsed.replace(tzinfo=timezone.utc)
                else:
                    parsed = parsed.replace(tzinfo=timezone.utc)
            # Convert to UTC
            target = parsed.astimezone(timezone.utc)
        except ValueError:
            pass

    if target is None:
        raise HarnessToolError(
            "INVALID_INPUT",
            f'Could not parse "{value}" as a duration (e.g. "10m", "2h", "1d") '
            f'or timestamp (e.g. "2026-03-14T09:00:00"). '
            f"Provide a local time and set the timezone parameter, or use a duration.",
        )

    # Reject times in the past (with 60s grace for clock skew)
    if target <= now + timedelta(seconds=60):
        raise HarnessToolError(
            "INVALID_INPUT",
            f"Scheduled time {target.isoformat()} is in the past or too close to now. "
            f"Current UTC time is {now.strftime('%Y-%m-%dT%H:%M:%SZ')}. "
            f"Provide a future time at least 1 minute from now.",
        )

    return target.isoformat()


async def _schedule_run(
    input: dict[str, Any], context: ToolContext
) -> dict[str, Any]:
    action = input.get("action", "")
    cp_base_url = context.config.control_plane_base_url
    token = context.config.internal_callback_token

    headers = {
        "content-type": "application/json",
        "x-arlo-internal-token": token,
    }
    if context.run_id:
        headers["x-arlo-run-id"] = context.run_id

    async with httpx.AsyncClient(timeout=10.0) as client:
        if action == "create":
            name = input.get("name", "")
            cron = input.get("cron", "")
            at = input.get("at", "")
            instruction = input.get("instruction", "")
            tz = input.get("timezone") or None

            if not name or not name.strip():
                raise HarnessToolError(
                    "INVALID_INPUT", "name is required for create action."
                )
            if not instruction or not instruction.strip():
                raise HarnessToolError(
                    "INVALID_INPUT",
                    "instruction is required for create action.",
                )

            # Must provide either cron or at, not both
            has_cron = bool(cron and cron.strip())
            has_at = bool(at and at.strip())

            if not has_cron and not has_at:
                raise HarnessToolError(
                    "INVALID_INPUT",
                    "Either 'cron' (recurring) or 'at' (one-shot) is required.",
                )
            if has_cron and has_at:
                raise HarnessToolError(
                    "INVALID_INPUT",
                    "Provide either 'cron' or 'at', not both.",
                )

            payload: dict[str, Any] = {
                "name": name.strip(),
                "taskType": "scheduled-agent-task",
                "payload": {"instruction": instruction.strip()},
                "status": "ACTIVE",
            }

            if has_at:
                # One-shot: parse duration/timestamp → absolute UTC
                next_run = _parse_at(at.strip(), tz)
                payload["schedule"] = "once"
                payload["nextRunAt"] = next_run
                if tz:
                    payload["timezone"] = tz
            else:
                # Recurring: validate 5-field cron (now in LOCAL time)
                if len(cron.strip().split()) != 5:
                    raise HarnessToolError(
                        "INVALID_INPUT",
                        "cron must be a 5-field expression: "
                        "minute hour day-of-month month day-of-week",
                    )
                payload["schedule"] = cron.strip()
                if tz:
                    payload["timezone"] = tz

            resp = await client.post(
                f"{cp_base_url}/internal/scheduled-jobs/create",
                json=payload,
                headers=headers,
            )
            if resp.status_code >= 400:
                raise HarnessToolError(
                    "SCHEDULE_ERROR",
                    f"Failed to create schedule: {resp.status_code} {resp.text}",
                )
            created = resp.json()
            result: dict[str, Any] = {
                "status": "created",
                "triggerId": created.get("triggerId"),
                "name": name.strip(),
            }
            if has_at:
                result["at"] = created.get("nextRunAt", next_run)
                result["type"] = "once"
            else:
                result["cron"] = cron.strip()
                result["type"] = "recurring"
            if tz:
                result["timezone"] = tz
            return result

        elif action == "update":
            trigger_id = input.get("trigger_id", "")
            if not trigger_id:
                raise HarnessToolError(
                    "INVALID_INPUT",
                    "trigger_id is required for update action.",
                )
            updates: dict[str, Any] = {}
            new_name = input.get("name")
            if new_name and new_name.strip():
                updates["name"] = new_name.strip()
            new_instruction = input.get("instruction")
            if new_instruction and new_instruction.strip():
                updates["payload"] = {"instruction": new_instruction.strip()}
            new_cron = input.get("cron")
            if new_cron and new_cron.strip():
                if len(new_cron.strip().split()) != 5:
                    raise HarnessToolError(
                        "INVALID_INPUT",
                        "cron must be a 5-field expression.",
                    )
                updates["schedule"] = new_cron.strip()
            new_tz = input.get("timezone")
            if new_tz is not None:
                updates["timezone"] = new_tz if new_tz else None

            if not updates:
                raise HarnessToolError(
                    "INVALID_INPUT",
                    "Provide at least one field to update (name, instruction, cron, timezone).",
                )

            resp = await client.patch(
                f"{cp_base_url}/internal/scheduled-jobs/{trigger_id}",
                json=updates,
                headers=headers,
            )
            if resp.status_code >= 400:
                raise HarnessToolError(
                    "SCHEDULE_ERROR",
                    f"Failed to update schedule: {resp.status_code} {resp.text}",
                )
            return {"status": "updated", "triggerId": trigger_id}

        elif action == "list":
            resp = await client.get(
                f"{cp_base_url}/internal/scheduled-jobs",
                headers=headers,
            )
            if resp.status_code >= 400:
                raise HarnessToolError(
                    "SCHEDULE_ERROR",
                    f"Failed to list schedules: {resp.status_code}",
                )
            jobs = resp.json()
            return {
                "schedules": [
                    {
                        "triggerId": j.get("triggerId"),
                        "name": j.get("name"),
                        "schedule": j.get("schedule"),
                        "status": j.get("status"),
                        "timezone": j.get("timezone"),
                        "lastRunAt": j.get("lastRunAt"),
                        "nextRunAt": j.get("nextRunAt"),
                    }
                    for j in jobs
                ]
            }

        elif action == "pause":
            trigger_id = input.get("trigger_id", "")
            if not trigger_id:
                raise HarnessToolError(
                    "INVALID_INPUT",
                    "trigger_id is required for pause action.",
                )
            resp = await client.post(
                f"{cp_base_url}/internal/scheduled-jobs/{trigger_id}/pause",
                headers=headers,
            )
            if resp.status_code >= 400:
                raise HarnessToolError(
                    "SCHEDULE_ERROR",
                    f"Failed to pause schedule: {resp.status_code}",
                )
            return {"status": "paused", "triggerId": trigger_id}

        elif action == "resume":
            trigger_id = input.get("trigger_id", "")
            if not trigger_id:
                raise HarnessToolError(
                    "INVALID_INPUT",
                    "trigger_id is required for resume action.",
                )
            resp = await client.post(
                f"{cp_base_url}/internal/scheduled-jobs/{trigger_id}/resume",
                headers=headers,
            )
            if resp.status_code >= 400:
                raise HarnessToolError(
                    "SCHEDULE_ERROR",
                    f"Failed to resume schedule: {resp.status_code}",
                )
            return {"status": "resumed", "triggerId": trigger_id}

        elif action == "delete":
            trigger_id = input.get("trigger_id", "")
            if not trigger_id:
                raise HarnessToolError(
                    "INVALID_INPUT",
                    "trigger_id is required for delete action.",
                )
            resp = await client.delete(
                f"{cp_base_url}/internal/scheduled-jobs/{trigger_id}",
                headers=headers,
            )
            if resp.status_code >= 400:
                raise HarnessToolError(
                    "SCHEDULE_ERROR",
                    f"Failed to delete schedule: {resp.status_code}",
                )
            return {"status": "deleted", "triggerId": trigger_id}

        else:
            raise HarnessToolError(
                "INVALID_INPUT", f'Unknown action "{action}".'
            )


system_schedule_tool = HarnessTool(
    id="system.schedule",
    description=(
        "Create, list, or manage scheduled tasks. Use this when the user wants "
        'something done on a recurring basis ("every morning", "at 5pm", '
        '"every Monday") or as a one-time delayed task ("in 10 minutes", '
        '"at 3pm today", "remind me in 2 hours").\n\n'
        "TIMEZONE HANDLING:\n"
        "- Cron expressions are in LOCAL time — the tool handles timezone conversion.\n"
        "- Use the user's local time from the system prompt. Do NOT convert to UTC yourself.\n"
        "- Set the 'timezone' parameter to an IANA name (e.g. 'America/Chicago') to anchor "
        "the schedule to a specific timezone. This ensures DST transitions are handled correctly.\n"
        "- Omit 'timezone' (null) for floating schedules that follow the user's current timezone.\n"
        "- Default to null for personal routines (morning briefing, daily reminder). "
        "Set timezone for location-specific events.\n\n"
        "ONE JOB PER REQUEST:\n"
        "- Create exactly ONE scheduled job per user request — either recurring (cron) "
        "or one-shot (at), never both.\n"
        "- If the user's intent is ambiguous (e.g. 'notify me at 1pm' could be today-only "
        "or daily), default to one-shot. If they want it recurring, they'll say so "
        "('every day', 'daily', 'every Monday').\n\n"
        "The instruction should describe INTENT — what and why, not how:\n"
        "- State the purpose and desired outcome clearly\n"
        "- Including specific actions is fine ('notify the user', 'check calendar') "
        "when the user's intent is clear\n"
        "- Do NOT write rigid step-by-step procedures or specify which tools to call\n\n"
        "Example good instruction: 'Morning briefing — check calendar, "
        "unread notifications, and overnight webhook activity. Notify the user with a summary.'\n"
        "Example good instruction: 'Remind the user to review open PRs.'\n"
        "Example bad instruction: 'Step 1: call web.fetch on calendar API. "
        "Step 2: call system.notify with title Morning Briefing.'\n\n"
        "The triggered task runs independently — it reads USER.md for "
        "preferences and uses judgment on how to execute."
    ),
    parameters={
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["create", "update", "list", "pause", "resume", "delete"],
                "description": (
                    "create = new schedule. update = modify name, instruction, cron, or timezone. "
                    "list = show all. pause/resume = toggle. delete = remove."
                ),
            },
            "name": {
                "type": "string",
                "description": (
                    "Human-readable name for the schedule (for create)."
                ),
            },
            "cron": {
                "type": "string",
                "description": (
                    "Standard 5-field cron expression in LOCAL time "
                    "(minute hour day-of-month month day-of-week). "
                    "Use the user's local time directly — do NOT convert to UTC. "
                    'Examples: "0 9 * * *" (daily at 9am local), '
                    '"0 9 * * 1-5" (weekdays at 9am local), '
                    '"30 17 * * *" (daily at 5:30pm local). '
                    "Use 'cron' for recurring or 'at' for one-shot — not both."
                ),
            },
            "at": {
                "type": "string",
                "description": (
                    "One-shot: a duration like '10m', '2h', '1d', '1h30m' "
                    "or a local timestamp like '2026-03-14T15:00:00' "
                    "(naive = interpreted in the 'timezone' parameter's zone, or UTC if not set). "
                    "The job fires once then auto-deletes. "
                    "Use 'at' for one-shot or 'cron' for recurring — not both."
                ),
            },
            "timezone": {
                "type": "string",
                "description": (
                    "IANA timezone name (e.g. 'America/Chicago', 'Europe/London'). "
                    "Anchors this schedule to a specific timezone for DST-correct firing. "
                    "Omit (null) for floating schedules that follow the user's stored timezone."
                ),
            },
            "instruction": {
                "type": "string",
                "description": (
                    "Context for the triggered task — what this job is about "
                    "and what to focus on. Describe the purpose, not the procedure. "
                    "Must be self-contained — the scheduled task has no "
                    "context from this conversation."
                ),
            },
            "trigger_id": {
                "type": "string",
                "description": (
                    "Schedule ID (for update, pause, resume, delete actions)."
                ),
            },
        },
        "required": ["action"],
    },
    run=_schedule_run,
)
