"""Job runner — port of runtime-job-runner.ts.

Orchestrates: API key -> tool registry -> memory -> skills -> prompt -> loop.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from .agent.loop import AgentLoopConfig, AgentLoopInput, run_agent_loop
from .config import RuntimeConfig
from .execution.policy import DefaultPolicyHooks
from .execution.redaction import register_secrets
from .prompt import build_agent_system_prompt
from .telemetry import task_duration as tel_task_duration, task_iterations as tel_task_iterations, task_outcome as tel_task_outcome, task_tool_calls as tel_task_tool_calls, timeout_hit as tel_timeout
from .tools.bash import create_bash_tool
from .tools.credential_env import fetch_credential_env
from .tools.credentials import credentials_tool
from .tools.files import file_edit_tool, file_read_tool, file_write_tool
from .tools.memory import memory_tool
from .tools.memory_db import memory_db_tool
from .tools.notify import system_notify_tool
from .tools.process import process_tool
from .tools.registry import ToolRegistry
from .tools.schedule import system_schedule_tool
from .tools.skills import discover_skills, skill_tool
from .tools.todo import todo_tool
from .tools.webhook import system_webhook_tool
from .tools.web import web_fetch_tool, web_search_tool
from .types import HarnessProgressEvent, RuntimeExecutionJobPayload
from .workspace.checkpoints import CheckpointStore
from .workspace.memory import load_memory_snapshot

logger = logging.getLogger("arlo_runtime")


@dataclass
class RuntimeJobSuccess:
    summary: str
    outputs: dict[str, Any]


@dataclass
class RuntimeJobFailure(Exception):
    code: str
    message: str
    retryable: bool
    failed_step_id: str | None = None
    details: dict[str, Any] | None = None


async def run_runtime_job(
    payload: RuntimeExecutionJobPayload,
    config: RuntimeConfig,
    on_progress: Callable[[HarnessProgressEvent], Awaitable[None]] | None = None,
    on_tool_call: Callable[..., Awaitable[None]] | None = None,
    on_interim_message: Callable[..., Awaitable[None]] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> RuntimeJobSuccess:
    """Run a single task end-to-end."""
    _on_progress = on_progress or _noop_progress
    _on_tool_call = on_tool_call or _noop_tool_call
    _on_interim_message = on_interim_message or _noop_interim_message
    _task_start = time.monotonic()

    # 1. Resolve routing config (injected by CP in dispatch payload)
    if not payload.routing:
        raise RuntimeJobFailure(
            code="AGENT_CONFIG_ERROR",
            message="No routing config in payload. CP must inject routing at dispatch.",
            retryable=False,
        )

    primary = payload.routing.primary
    auxiliary = payload.routing.auxiliary
    provider = primary.provider
    model = primary.model
    api_key = primary.api_key
    logger.info("Primary: %s/%s | Auxiliary: %s/%s", provider, model, auxiliary.provider, auxiliary.model)

    if not api_key:
        raise RuntimeJobFailure(
            code="AGENT_CONFIG_ERROR",
            message=f"No API key found for provider {provider}.",
            retryable=False,
        )

    # 2. Fetch credential env (best-effort, before tool registry)
    credential_env, credential_map = await fetch_credential_env(config, payload.run_id)
    if credential_env:
        register_secrets(credential_env.values())

    # 3. Create tool registry (all 15 tools)
    bash_tool = create_bash_tool()
    registry = ToolRegistry(
        [
            bash_tool,
            credentials_tool,
            file_read_tool,
            file_write_tool,
            file_edit_tool,
            memory_tool,
            memory_db_tool,
            system_notify_tool,
            process_tool,
            skill_tool,
            system_schedule_tool,
            system_webhook_tool,
            todo_tool,
            web_search_tool,
            web_fetch_tool,
        ]
    )

    # 4. Load memory snapshots
    memory = load_memory_snapshot(config.workspace_dir)

    # 5. Discover skills
    skills = discover_skills(config.skill_dirs or [])

    # 6. Build system prompt
    if payload.workspace is not None:
        logger.info(
            "workspace.received id=%s name=%s isDefault=%s briefingLen=%d",
            payload.workspace.workspace_id,
            payload.workspace.name,
            payload.workspace.is_default,
            len(payload.workspace.briefing) if payload.workspace.briefing else 0,
        )
    else:
        logger.info("workspace.received: <none>")
    system_prompt = build_agent_system_prompt(payload, config, memory, skills)

    # 7. Build conversation history
    conversation_history = _build_conversation_history(payload)

    # 8. Resolve effective timeout
    timeout_ms = _resolve_effective_timeout_ms(payload, config)

    await _on_progress(
        HarnessProgressEvent(
            status="RUNNING",
            message="Starting iterative agent loop",
            metadata={
                "phase": "agent.loop.started",
                "provider": provider,
                "model": model,
                "maxIterations": config.agent.max_iterations,
            },
        )
    )

    # 9. Run agent loop
    from .tools.registry import ToolContext

    result = await run_agent_loop(
        AgentLoopConfig(
            provider=provider,
            model=model,
            api_key=api_key,
            base_url=primary.base_url,
            aux_provider=auxiliary.provider,
            aux_model=auxiliary.model,
            aux_api_key=auxiliary.api_key,
            aux_base_url=auxiliary.base_url,
            max_iterations=config.agent.max_iterations,
            hard_timeout_ms=config.agent.hard_timeout_ms,
            max_output_tokens=config.agent.max_output_tokens,
            tool_result_prune_threshold=config.agent.tool_result_prune_threshold,
            compression=config.agent.compression,
            reflection=config.agent.reflection,
        ),
        AgentLoopInput(
            system_prompt=system_prompt,
            user_message=payload.instruction,
            conversation_history=conversation_history,
            tools=registry.available_tools(),
            tool_context=(_tool_context := ToolContext(
                config=config,
                timeout_ms=timeout_ms,
                run_id=payload.run_id,
                conversation_id=payload.conversation_id,
                user_id=payload.user_id,
                workspace_id=payload.workspace.workspace_id if payload.workspace else None,
                credential_env=credential_env,
                credential_map=credential_map,
            )),
            payload=payload,
            policy_hooks=DefaultPolicyHooks(registry.get),
            on_progress=_on_progress,
            on_tool_call=_on_tool_call,
            on_interim_message=_on_interim_message,
            workspace_dir=config.workspace_dir,
            is_cancelled=is_cancelled,
        ),
    )

    await _on_progress(
        HarnessProgressEvent(
            status="COMPLETED",
            message=(
                f"Agent loop completed after {result.iterations} iteration(s), "
                f"{result.tool_call_count} tool call(s)"
            ),
            metadata={
                "phase": "agent.loop.completed",
                "iterations": result.iterations,
                "toolCallCount": result.tool_call_count,
            },
        )
    )

    # --- Telemetry: task-level metrics ---
    origin = payload.origin or "user_message"
    _was_cancelled = result.final_text and "cancelled" in result.final_text.lower()
    _was_timeout = result.final_text and "hard timeout" in result.final_text.lower()
    _status = "cancelled" if _was_cancelled else "timeout" if _was_timeout else "completed"
    tel_task_outcome.labels(status=_status).inc()
    tel_task_duration.labels(origin=origin).observe(time.monotonic() - _task_start)
    tel_task_iterations.observe(result.iterations)
    tel_task_tool_calls.observe(result.tool_call_count)
    # memory_saves_per_turn: populated by the memory tool via
    # ToolContext.memory_saves_this_turn. Recording happens here at task
    # end so zero-save turns are captured in the histogram too (not just
    # turns where the tool fired).
    from .telemetry import memory_saves_per_turn as tel_memory_saves_per_turn
    tel_memory_saves_per_turn.observe(_tool_context.memory_saves_this_turn)

    # --- Post-task work: reflection, scoring, turn save ---
    # #64 fix: collect tasks and drain them with a timeout so SIGTERM doesn't
    # silently drop in-flight work. 8s is generous — all three are fast LLM
    # calls or local SQLite writes.
    _post_tasks: list[asyncio.Task[Any]] = []

    from .agent.reflection import maybe_reflect
    _post_tasks.append(asyncio.create_task(
        maybe_reflect(
            instruction=payload.instruction,
            conversation=conversation_history,
            tool_call_count=result.tool_call_count,
            iterations=result.iterations,
            final_text=result.final_text,
            origin=payload.origin or "user_message",
            workspace_dir=config.workspace_dir,
            api_key=auxiliary.api_key,
            model=auxiliary.model,
            provider=auxiliary.provider,
            base_url=auxiliary.base_url,
            reflection_config=config.agent.reflection,
            workspace_id=payload.workspace.workspace_id if payload.workspace else None,
        )
    ))

    if config.agent.scoring.enabled:
        from .agent.scoring import maybe_score_task
        _post_tasks.append(asyncio.create_task(
            maybe_score_task(
                instruction=payload.instruction,
                final_text=result.final_text,
                execution_trace=result.execution_trace,
                origin=payload.origin or "user_message",
                api_key=auxiliary.api_key,
                model=auxiliary.model,
                run_id=payload.run_id,
                cp_base_url=config.control_plane_base_url,
                cp_token=config.internal_callback_token,
            )
        ))

    if (payload.origin or "user_message") == "user_message":
        from .memory.turns import save_conversation_turn
        _post_tasks.append(asyncio.create_task(
            save_conversation_turn(
                run_id=payload.run_id,
                user_id=payload.user_id,
                conversation_id=payload.conversation_id,
                instruction=payload.instruction,
                final_text=result.final_text,
                tool_call_count=result.tool_call_count,
                iterations=result.iterations,
                workspace_dir=config.workspace_dir,
                workspace_id=payload.workspace.workspace_id if payload.workspace else None,
            )
        ))

    if _post_tasks:
        _done, _pending = await asyncio.wait(_post_tasks, timeout=8.0)
        for t in _pending:
            logger.warning("post-task work did not finish within drain window, cancelling")
            t.cancel()

    outputs_dict: dict[str, Any] = {
        "finalText": result.final_text,
        "toolCallCount": result.tool_call_count,
        "iterations": result.iterations,
        "runtimeId": config.runtime_id,
    }
    if result.tool_usage:
        outputs_dict["toolUsage"] = result.tool_usage
    if result.token_usage:
        outputs_dict["tokenUsage"] = result.token_usage
    if result.input_requests:
        outputs_dict["inputRequests"] = result.input_requests
    if result.execution_trace:
        outputs_dict["executionTrace"] = result.execution_trace

    return RuntimeJobSuccess(
        summary=result.final_text[:120],
        outputs=outputs_dict,
    )


def _build_conversation_history(
    payload: RuntimeExecutionJobPayload,
) -> list[dict[str, str]]:
    """Extract recent user/assistant messages, sorted, deduped."""
    messages = payload.context.recent_messages
    if not messages:
        return []

    filtered = [
        m
        for m in messages
        if m.role in ("user", "assistant") and m.text and m.text.strip()
    ]
    sorted_msgs = sorted(filtered, key=lambda m: m.order_index)

    # Drop last user message if it matches instruction (avoid duplication)
    if sorted_msgs and sorted_msgs[-1].role == "user":
        if sorted_msgs[-1].text.strip() == payload.instruction.strip():
            sorted_msgs.pop()

    return [{"role": m.role, "content": m.text} for m in sorted_msgs]


def _resolve_effective_timeout_ms(
    payload: RuntimeExecutionJobPayload,
    config: RuntimeConfig,
) -> int:
    max_by_constraint = max(1, payload.constraints.max_duration_seconds) * 1000
    runtime_timeout = payload.runtime.timeout if payload.runtime else max_by_constraint
    return max(
        1,
        min(
            runtime_timeout,
            max_by_constraint,
            config.max_task_timeout_seconds * 1000,
        ),
    )


async def _noop_progress(event: HarnessProgressEvent) -> None:
    pass


async def _noop_tool_call(*args: Any, **kwargs: Any) -> None:
    pass


async def _noop_interim_message(*args: Any, **kwargs: Any) -> None:
    pass
