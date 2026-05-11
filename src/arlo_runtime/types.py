"""Pydantic models for the conversation model domain types."""

from __future__ import annotations

import time
from typing import Any, Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Conversation context types
# ---------------------------------------------------------------------------

class RecentMessage(BaseModel):
    message_id: str = Field(alias="messageId")
    role: Literal["user", "assistant", "system", "tool"]
    order_index: int = Field(alias="orderIndex")
    timestamp: str
    text: str

    model_config = {"populate_by_name": True}


class RecentItem(BaseModel):
    item_id: str = Field(alias="itemId")
    turn_id: str = Field(alias="turnId")
    type: Literal[
        "USER_MESSAGE",
        "ASSISTANT_MESSAGE",
        "INTERIM_ASSISTANT_MESSAGE",
        "TOOL_CALL",
        "PROGRESS",
    ]
    status: Literal["STARTED", "DELTA", "COMPLETED", "FAILED"]
    created_at: str = Field(alias="createdAt")
    payload: dict[str, Any] = Field(default_factory=dict)

    model_config = {"populate_by_name": True}


class ConversationContextPack(BaseModel):
    current_turn_id: str | None = Field(default=None, alias="currentTurnId")
    recent_messages: list[RecentMessage] = Field(
        default_factory=list, alias="recentMessages"
    )
    recent_items: list[RecentItem] = Field(
        default_factory=list, alias="recentItems"
    )
    previous_outputs: dict[str, Any] | None = Field(
        default=None, alias="previousOutputs"
    )
    user_preferences: dict[str, Any] | None = Field(
        default=None, alias="userPreferences"
    )

    model_config = {"populate_by_name": True}



# ---------------------------------------------------------------------------
# Job constraints & runtime info
# ---------------------------------------------------------------------------

class JobConstraints(BaseModel):
    max_duration_seconds: int = Field(default=900, alias="maxDurationSeconds")
    allow_network: bool = Field(default=True, alias="allowNetwork")
    allow_file_write: bool = Field(default=True, alias="allowFileWrite")
    allow_browser_navigation: bool = Field(
        default=True, alias="allowBrowserNavigation"
    )
    sandboxed: bool = True
    tool_allowlist: list[str] | None = Field(
        default=None, alias="toolAllowlist"
    )
    tool_denylist: list[str] | None = Field(
        default=None, alias="toolDenylist"
    )

    model_config = {"populate_by_name": True}


class RuntimeInfo(BaseModel):
    runtime_id: str = Field(alias="runtimeId")
    timeout: int
    priority: Literal["low", "normal", "high"] = "normal"

    model_config = {"populate_by_name": True}


# ---------------------------------------------------------------------------
# Provider config (injected by CP at dispatch time)
# ---------------------------------------------------------------------------

class ProviderConfig(BaseModel):
    provider: str
    model: str
    api_key: str = Field(alias="apiKey")
    base_url: str | None = Field(default=None, alias="baseUrl")

    model_config = {"populate_by_name": True}


class ModelRoutingConfig(BaseModel):
    primary: ProviderConfig
    auxiliary: ProviderConfig

    model_config = {"populate_by_name": True}


# ---------------------------------------------------------------------------
# Workspace (injected by CP so the agent knows which focus context it's in)
# ---------------------------------------------------------------------------

class WorkspacePayload(BaseModel):
    workspace_id: str = Field(alias="workspaceId")
    name: str
    is_default: bool = Field(alias="isDefault")
    briefing: str | None = None

    model_config = {"populate_by_name": True}


# ---------------------------------------------------------------------------
# Job payload
# ---------------------------------------------------------------------------

class RuntimeExecutionJobPayload(BaseModel):
    job_id: str = Field(alias="jobId")
    run_id: str = Field(alias="runId")
    conversation_id: str = Field(default="", alias="conversationId")
    user_id: str | None = Field(default=None, alias="userId")
    origin: Literal["user_message", "webhook", "scheduled", "delegation"] = Field(
        default="user_message"
    )
    instruction: str
    constraints: JobConstraints = Field(default_factory=JobConstraints)
    context: ConversationContextPack = Field(default_factory=ConversationContextPack)
    workspace: WorkspacePayload | None = Field(default=None)
    runtime: RuntimeInfo | None = Field(default=None)
    requested_at: str = Field(alias="requestedAt")
    routing: ModelRoutingConfig | None = Field(default=None)
    user_timezone: str | None = Field(default=None, alias="userTimezone")

    model_config = {"populate_by_name": True}


# ---------------------------------------------------------------------------
# Harness types (from harness-types.ts)
# ---------------------------------------------------------------------------

class HarnessStep(BaseModel):
    step_id: str = Field(alias="stepId")
    tool_id: str = Field(alias="toolId")
    input: dict[str, Any]

    model_config = {"populate_by_name": True}


class HarnessCheckpointError(BaseModel):
    step_id: str | None = Field(default=None, alias="stepId")
    code: str
    message: str
    details: dict[str, Any] | None = None

    model_config = {"populate_by_name": True}


class HarnessCheckpoint(BaseModel):
    run_id: str = Field(alias="runId")
    job_id: str = Field(alias="jobId")
    status: Literal["RUNNING", "COMPLETED", "FAILED"]
    current_step_index: int = Field(alias="currentStepIndex")
    steps: list[HarnessStep]
    outputs: dict[str, Any]
    started_at: str = Field(alias="startedAt")
    updated_at: str = Field(alias="updatedAt")
    error: HarnessCheckpointError | None = None

    model_config = {"populate_by_name": True}


class HarnessProgressEvent(BaseModel):
    step_id: str | None = Field(default=None, alias="stepId")
    status: Literal["RUNNING", "COMPLETED", "FAILED"]
    message: str
    metadata: dict[str, Any] | None = None

    model_config = {"populate_by_name": True}


# ---------------------------------------------------------------------------
# Payload normalisation
# ---------------------------------------------------------------------------

_DEFAULT_CONSTRAINTS = JobConstraints()


def _extract_instruction(raw: dict[str, Any]) -> str:
    """Derive instruction from payload, falling back to context messages."""
    instruction = raw.get("instruction")
    if isinstance(instruction, str) and instruction.strip():
        return instruction

    context = raw.get("context")
    if isinstance(context, dict):
        messages = context.get("recentMessages") or context.get("recent_messages")
        if isinstance(messages, list) and messages:
            for msg in reversed(messages):
                if isinstance(msg, dict) and msg.get("role") == "user":
                    text = msg.get("text", "")
                    if isinstance(text, str) and text.strip():
                        return text.strip()

    return 'echo "No instruction provided"'


def normalize_job_payload(
    raw: dict[str, Any],
    runtime_id: str,
) -> RuntimeExecutionJobPayload:
    """Normalise an incoming wire payload into the full RuntimeExecutionJobPayload."""
    run_id = str(raw.get("runId") or raw.get("run_id") or "")
    if not run_id:
        raise ValueError("Job payload missing required field: runId")

    # Already a full payload — pass through
    if (
        isinstance(raw.get("instruction"), str)
        and raw.get("constraints")
        and (raw.get("jobId") or raw.get("job_id"))
    ):
        return RuntimeExecutionJobPayload.model_validate(raw)

    # Simpler wire payload — fill defaults
    now_ms = int(time.time() * 1000)
    context_raw = raw.get("context") or {"recentMessages": [], "recentItems": []}

    runtime_raw = raw.get("runtime")
    runtime = (
        RuntimeInfo.model_validate(runtime_raw)
        if runtime_raw
        else RuntimeInfo(
            runtimeId=runtime_id,
            timeout=_DEFAULT_CONSTRAINTS.max_duration_seconds * 1000,
            priority="normal",
        )
    )

    workspace_raw = raw.get("workspace")
    workspace = (
        WorkspacePayload.model_validate(workspace_raw)
        if isinstance(workspace_raw, dict)
        else None
    )

    return RuntimeExecutionJobPayload(
        jobId=str(raw.get("jobId") or raw.get("job_id") or f"job-{run_id}-{now_ms}"),
        runId=run_id,
        conversationId=str(raw.get("conversationId") or raw.get("conversation_id") or ""),
        userId=raw.get("userId") or raw.get("user_id") or None,
        origin=raw.get("origin") or "user_message",
        instruction=_extract_instruction(raw),
        constraints=_DEFAULT_CONSTRAINTS,
        context=ConversationContextPack.model_validate(context_raw),
        workspace=workspace,
        runtime=runtime,
        requestedAt=str(
            raw.get("requestedAt")
            or raw.get("requested_at")
            or time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime())
        ),
        routing=raw.get("routing") or None,
        userTimezone=raw.get("userTimezone") or raw.get("user_timezone") or None,
    )
