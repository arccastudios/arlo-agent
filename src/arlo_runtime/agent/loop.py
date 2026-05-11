"""Agent loop — port of agent-loop.ts runAgentLoop.

The core iterative LLM→tool→LLM loop.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from ..config import CompressionConfig, ReflectionConfig
from ..telemetry import (
    compression_triggers as tel_compression,
    llm_latency as tel_llm_latency,
    llm_requests as tel_llm_requests,
    llm_tokens as tel_llm_tokens,
    loop_detected as tel_loop_detected,
    timeout_hit as tel_timeout,
    tool_calls_total as tel_tool_calls,
    tool_duration as tel_tool_duration,
    tool_errors as tel_tool_errors,
    tool_id_to_category,
)
from ..tools.registry import HarnessTool, HarnessToolError, ToolContext, ToolRegistry
from ..types import HarnessProgressEvent, HarnessStep, RuntimeExecutionJobPayload
from .budget import get_budget_warning, prune_tool_result
from .compression import compress_if_needed
from .providers import (
    LLMResponse, ToolCall, TokenUsage, _add_usage,
    call_anthropic, call_anthropic_stream,
    call_openai, call_openai_stream,
    is_openai_compat,
)
from .redact import redact_sensitive_text

logger = logging.getLogger("arlo_runtime")

LOOP_WINDOW = 5
LOOP_THRESHOLD = 3


@dataclass
class AgentLoopConfig:
    provider: str  # "openai" | "anthropic" | "openrouter" etc.
    model: str
    api_key: str
    base_url: str | None = None
    aux_provider: str = "anthropic"
    aux_model: str = "claude-haiku-4-5-20251001"
    aux_api_key: str = ""
    aux_base_url: str | None = None
    max_iterations: int = 25
    hard_timeout_ms: int = 600_000
    max_output_tokens: int = 4096
    tool_result_prune_threshold: int = 6_000
    compression: CompressionConfig | None = None
    reflection: ReflectionConfig | None = None


@dataclass
class AgentLoopInput:
    system_prompt: str
    user_message: str
    conversation_history: list[dict[str, str]] | None = None
    tools: list[HarnessTool] = field(default_factory=list)
    tool_context: ToolContext | None = None
    payload: RuntimeExecutionJobPayload | None = None
    policy_hooks: Any = None
    on_progress: Callable[[HarnessProgressEvent], Awaitable[None]] | None = None
    on_tool_call: Callable[..., Awaitable[None]] | None = None
    on_interim_message: Callable[..., Awaitable[None]] | None = None
    workspace_dir: str | None = None
    is_cancelled: Callable[[], bool] | None = None


@dataclass
class AgentLoopResult:
    final_text: str
    tool_call_count: int
    iterations: int
    outputs: dict[str, Any]
    input_requests: list[dict[str, Any]] = field(default_factory=list)
    tool_usage: dict[str, int] = field(default_factory=dict)
    token_usage: dict[str, int] = field(default_factory=dict)
    execution_trace: list[dict[str, Any]] = field(default_factory=list)


def _hash_input(tool_id: str, input_data: dict[str, Any]) -> str:
    h = hashlib.sha256()
    h.update(tool_id.encode())
    h.update(json.dumps(input_data, sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def _summarize_for_trace(value: Any, max_chars: int) -> str:
    s = value if isinstance(value, str) else json.dumps(value, default=str)
    return s[:max_chars] + "…" if len(s) > max_chars else s


async def _safe_tool_call(
    cb: Callable[..., Awaitable[None]] | None,
    /,
    **kwargs: Any,
) -> None:
    """Fire-and-forget tool_call emission. Never raises."""
    if cb is None:
        return
    try:
        await cb(**kwargs)
    except Exception as exc:
        # #63 fix: WARNING so CP callback failures are visible in prod logs
        logger.warning("tool_call emission failed (non-fatal): %s", exc)


async def _safe_interim_message(
    cb: Callable[..., Awaitable[None]] | None,
    /,
    **kwargs: Any,
) -> None:
    """Fire-and-forget interim-message emission. Never raises."""
    if cb is None:
        return
    try:
        await cb(**kwargs)
    except Exception as exc:
        logger.warning("interim_message emission failed (non-fatal): %s", exc)


_ENSURE_FINAL_TEXT_TIMEOUT_S = 30.0


async def _ensure_final_text(
    config: AgentLoopConfig,
    messages: list[Any],
    system_prompt: str,
) -> tuple[str, TokenUsage]:
    """One final LLM call with no tools to get a text response."""
    use_openai_compat = is_openai_compat(config.provider)
    nudge = (
        {"role": "system", "content": "Please provide your final response as text."}
        if use_openai_compat
        else {"role": "user", "content": "[System] Please provide your final response."}
    )
    try:
        # #69 fix: bound the call so a hung provider can't stall the task indefinitely
        if use_openai_compat:
            resp = await asyncio.wait_for(
                call_openai(config.api_key, config.model, [*messages, nudge], [], base_url=config.base_url),
                timeout=_ENSURE_FINAL_TEXT_TIMEOUT_S,
            )
        else:
            resp = await asyncio.wait_for(
                call_anthropic(config.api_key, config.model, [*messages, nudge], [], system_prompt),
                timeout=_ENSURE_FINAL_TEXT_TIMEOUT_S,
            )
        return (resp.text_content or "").strip() or "Done.", resp.usage
    except Exception as exc:
        logger.warning("_ensure_final_text failed: %s", exc)  # #58 fix
        return "Done.", TokenUsage()


async def run_agent_loop(
    config: AgentLoopConfig,
    input: AgentLoopInput,
) -> AgentLoopResult:
    """Run the iterative agent loop."""
    # Build tool maps
    tool_map: dict[str, HarnessTool] = {t.id: t for t in input.tools}
    sanitized_map: dict[str, HarnessTool] = {
        t.id.replace(".", "_"): t for t in input.tools
    }

    registry = ToolRegistry(input.tools)
    tool_defs = registry.to_tool_definitions(config.provider)

    # Build initial messages
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in (input.conversation_history or [])
    ]

    messages: list[Any]
    if is_openai_compat(config.provider):
        messages = [
            {"role": "system", "content": input.system_prompt},
            *history,
            {"role": "user", "content": input.user_message},
        ]
    else:
        messages = [
            *history,
            {"role": "user", "content": input.user_message},
        ]

    outputs: dict[str, Any] = {}
    tool_call_count = 0
    tool_usage: dict[str, int] = {}
    accumulated_usage = TokenUsage()
    iterations = 0
    recent_hashes: list[str] = []
    last_interim_text: str = ""  # #62 fix: deduplicate identical consecutive interim messages
    nudge_count = 0  # #74 fix: hard-stop after repeated loop-detector nudges
    deadline = time.monotonic() + config.hard_timeout_ms / 1000
    timed_out = False  # #52 fix: tracks hard-timeout path to skip post-loop LLM call
    prune_threshold = config.tool_result_prune_threshold

    on_progress = input.on_progress or (lambda _: None)  # type: ignore
    on_tool_call = input.on_tool_call
    on_interim_message = input.on_interim_message
    trace_spans: list[dict[str, Any]] = []

    for iterations in range(config.max_iterations):
        # Check cancellation
        if input.is_cancelled and input.is_cancelled():
            return AgentLoopResult(
                final_text="Task was cancelled.",
                tool_call_count=tool_call_count,
                iterations=iterations,
                outputs=outputs,
                input_requests=input.tool_context.input_requests if input.tool_context else [],
                tool_usage=tool_usage,
                token_usage=accumulated_usage.to_dict(),
                execution_trace=trace_spans,
            )

        # Check timeout
        if time.monotonic() > deadline:
            timed_out = True  # #52 fix: set before break to skip post-loop LLM call
            tel_timeout.labels(type="hard").inc()
            await on_progress(
                HarnessProgressEvent(
                    status="RUNNING",
                    message="Agent loop reached hard timeout; returning partial result.",
                    metadata={
                        "phase": "agent.timeout",
                        "iterations": iterations,
                        "toolCallCount": tool_call_count,
                    },
                )
            )
            break

        # Call LLM (streaming). on_text_done fires the moment the first tool_use
        # block starts mid-stream — before tool inputs finish arriving. This lets
        # the interim message reach the client ~400ms after the request instead of
        # waiting for the full 3-5s blocking response.
        async def _on_text_done(text: str) -> None:
            nonlocal last_interim_text
            stripped = text.strip()
            if stripped and stripped != last_interim_text:
                last_interim_text = stripped
                await _safe_interim_message(
                    on_interim_message,
                    text=stripped,
                    iteration=iterations,
                    metadata={"toolsAboutToFire": []},
                )
                trace_spans.append({
                    "type": "reasoning",
                    "text": stripped[:500],
                    "iteration": iterations,
                })

        _llm_start = time.monotonic()
        if is_openai_compat(config.provider):
            llm_response = await call_openai_stream(
                config.api_key, config.model, messages, tool_defs,
                config.max_output_tokens, base_url=config.base_url,
                on_text_done=_on_text_done,
            )
        else:
            llm_response = await call_anthropic_stream(
                config.api_key, config.model, messages, tool_defs,
                input.system_prompt, config.max_output_tokens,
                on_text_done=_on_text_done,
            )
        _llm_elapsed = time.monotonic() - _llm_start

        # Telemetry: LLM call
        tel_llm_requests.labels(model=config.model, provider=config.provider).inc()
        tel_llm_latency.labels(model=config.model).observe(_llm_elapsed)
        tel_llm_tokens.labels(direction="input", model=config.model).inc(llm_response.usage.input_tokens)
        tel_llm_tokens.labels(direction="output", model=config.model).inc(llm_response.usage.output_tokens)
        if llm_response.usage.cache_read_input_tokens:
            tel_llm_tokens.labels(direction="cache_read", model=config.model).inc(llm_response.usage.cache_read_input_tokens)
        if llm_response.usage.cache_creation_input_tokens:
            tel_llm_tokens.labels(direction="cache_create", model=config.model).inc(llm_response.usage.cache_creation_input_tokens)

        accumulated_usage = _add_usage(accumulated_usage, llm_response.usage)

        # No tool calls → done
        if not llm_response.tool_calls:
            final_text = (llm_response.text_content or "").strip()
            if not final_text:
                final_text, final_usage = await _ensure_final_text(
                    config, messages, input.system_prompt
                )
                accumulated_usage = _add_usage(accumulated_usage, final_usage)
            return AgentLoopResult(
                final_text=final_text,
                tool_call_count=tool_call_count,
                iterations=iterations + 1,
                outputs=outputs,
                input_requests=input.tool_context.input_requests if input.tool_context else [],
                tool_usage=tool_usage,
                token_usage=accumulated_usage.to_dict(),
                execution_trace=trace_spans,
            )

        # Push assistant message
        messages.append(llm_response.raw_assistant_message)

        # Interim narration — if the model spoke AND is about to use tools,
        # that text is in-progress agent speech the user should see NOW, not
        # buried at the end of the turn. Emit before processing tool calls so
        # conversation order (narration → tool rows) is correct in the UI.
        #
        # Condition:
        #   - has tool_calls (otherwise this is the final iteration, handled
        #     via the "no tool calls → done" branch above and /complete path)
        #   - has non-empty text_content after stripping
        # Only when both are true is this interim narration.
        #
        # TODO(verbosity): if interims in production regularly exceed a
        # reasonable length (say >400 chars, or multi-paragraph walls), add
        # a soft cap here (text[:400] + "…") or tighten the system prompt's
        # "one short sentence" guidance. Measure first — don't cap
        # preemptively. Trigger: user complaint about chatty interims, or
        # DB query showing median interim length > 400 chars.
        if llm_response.text_content:
            interim_text = llm_response.text_content.strip()
            # #62 fix: skip duplicate consecutive interim messages
            if interim_text and interim_text != last_interim_text:
                last_interim_text = interim_text
                await _safe_interim_message(
                    on_interim_message,
                    text=interim_text,
                    iteration=iterations,
                    metadata={
                        "toolsAboutToFire": [tc.name for tc in llm_response.tool_calls],
                    },
                )
                # Reasoning span — captures WHY the agent is about to act.
                trace_spans.append({
                    "type": "reasoning",
                    "text": interim_text[:500],
                    "iteration": iterations,
                })

        # Process tool calls — run concurrently (up to 3 at a time).
        # The model expressed parallelism intent by issuing multiple calls in
        # one response; gather() honors that. Step IDs are pre-allocated from
        # _base_count so they're stable regardless of execution order.
        _base_count = tool_call_count
        _semaphore = asyncio.Semaphore(3)

        async def _run_one(tc: ToolCall, tc_index: int) -> tuple[int, dict[str, Any]]:
            tool = tool_map.get(tc.name) or sanitized_map.get(tc.name)

            if tool is None:
                unknown_result: dict[str, Any] = {"error": f"Unknown tool: {tc.name}"}
                w = get_budget_warning(iterations, config.max_iterations)
                if w:
                    unknown_result["_budget_warning"] = w
                return tc_index, {"toolCallId": tc.id, "result": unknown_result}

            # #63 fix: use the LLM-generated tool call ID as step_id. The model
            # assigns a unique id to each tool call it emits; using it directly
            # eliminates any theoretical collision across loop retries and is
            # stable across cp_client retries of the same callback.
            step_id = tc.id or f"iter-{iterations}-{tool.id}-{_base_count + tc_index}"
            step = HarnessStep(stepId=step_id, toolId=tool.id, input=tc.input)

            # REQUESTED fires before acquiring the semaphore so all tool rows
            # appear in the UI simultaneously.
            await _safe_tool_call(
                on_tool_call,
                step_id=step_id,
                tool_id=tool.id,
                phase="REQUESTED",
                args=tc.input if isinstance(tc.input, dict) else {"value": tc.input},
                metadata={"iteration": iterations, "toolName": tc.name},
            )

            async with _semaphore:
                await on_progress(
                    HarnessProgressEvent(
                        stepId=step_id,
                        status="RUNNING",
                        message=f"Running {tc.name}",
                        metadata={
                            "phase": "tool.started",
                            "toolId": tc.name,
                            "iteration": iterations,
                            "input": _summarize_for_trace(tc.input, 300),
                        },
                    )
                )

                result: dict[str, Any]
                _tool_category = tool_id_to_category(tool.id)
                _tool_start = time.monotonic()
                _tool_failed: tuple[str, str] | None = None
                try:
                    if input.policy_hooks:
                        await input.policy_hooks.before_tool(input.payload, step)

                    result = await tool.run(tc.input, input.tool_context)  # type: ignore

                    if input.policy_hooks:
                        await input.policy_hooks.after_tool(input.payload, step, result)

                    tel_tool_calls.labels(tool_category=_tool_category).inc()
                    tel_tool_duration.labels(tool_category=_tool_category).observe(time.monotonic() - _tool_start)
                except Exception as err:
                    error_msg = str(err)
                    error_code = (
                        err.code if isinstance(err, HarnessToolError) else "TOOL_ERROR"
                    )
                    result = {"error": error_msg, "code": error_code}
                    _tool_failed = (error_msg, error_code)

                    tel_tool_calls.labels(tool_category=_tool_category).inc()
                    tel_tool_errors.labels(tool_category=_tool_category, error_type=error_code).inc()
                    tel_tool_duration.labels(tool_category=_tool_category).observe(time.monotonic() - _tool_start)

                    await on_progress(
                        HarnessProgressEvent(
                            stepId=step_id,
                            status="FAILED",
                            message=f"{tc.name} failed: {error_msg}",
                            metadata={
                                "phase": "tool.failed",
                                "toolId": tc.name,
                                "code": error_code,
                            },
                        )
                    )

                    await _safe_tool_call(
                        on_tool_call,
                        step_id=step_id,
                        tool_id=tool.id,
                        phase="FAILED",
                        error=error_msg,
                        metadata={
                            "code": error_code,
                            "iteration": iterations,
                            "durationMs": int((time.monotonic() - _tool_start) * 1000),
                        },
                    )

                outputs[step_id] = result
                tool_usage[tool.id] = tool_usage.get(tool.id, 0) + 1

                result_with_warning = {**result}
                w = get_budget_warning(iterations, config.max_iterations)
                if w:
                    result_with_warning["_budget_warning"] = w

                await on_progress(
                    HarnessProgressEvent(
                        stepId=step_id,
                        status="COMPLETED",
                        message=f"{tc.name} completed",
                        metadata={
                            "phase": "tool.completed",
                            "toolId": tc.name,
                            "iteration": iterations,
                            "resultSummary": _summarize_for_trace(result, 500),
                        },
                    )
                )

                if _tool_failed is None:
                    _completed_metadata: dict[str, Any] = {
                        "iteration": iterations,
                        "durationMs": int((time.monotonic() - _tool_start) * 1000),
                    }
                    if tool.id == "credentials":
                        cred_scope = result.get("credentialScope")
                        if cred_scope:
                            _completed_metadata["credentialScope"] = cred_scope
                    await _safe_tool_call(
                        on_tool_call,
                        step_id=step_id,
                        tool_id=tool.id,
                        phase="COMPLETED",
                        args=tc.input if isinstance(tc.input, dict) else {"value": tc.input},
                        result=_summarize_for_trace(result, 500),
                        metadata=_completed_metadata,
                    )

                _duration_ms = int((time.monotonic() - _tool_start) * 1000)
                trace_spans.append({
                    "type": "tool_call",
                    "stepId": step_id,
                    "toolId": tool.id,
                    "input": _summarize_for_trace(tc.input, 200),
                    "success": _tool_failed is None,
                    "error": _tool_failed[0] if _tool_failed else None,
                    "durationMs": _duration_ms,
                    "iteration": iterations,
                })

                return tc_index, {"toolCallId": tc.id, "result": result_with_warning}

        _pairs = await asyncio.gather(
            *[_run_one(tc, i) for i, tc in enumerate(llm_response.tool_calls)]
        )
        # Preserve the order the model issued calls — required for correct
        # tool_call_id pairing in the next LLM message.
        tool_results: list[dict[str, Any]] = [
            r for _, r in sorted(_pairs, key=lambda x: x[0])
        ]
        tool_call_count = _base_count + len(llm_response.tool_calls)

        # Append tool results to messages (prune, then redact secrets)
        if is_openai_compat(config.provider):
            for tr in tool_results:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tr["toolCallId"],
                        "content": redact_sensitive_text(
                            prune_tool_result(
                                json.dumps(tr["result"], default=str),
                                prune_threshold,
                            )
                        ),
                    }
                )
        else:
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": tr["toolCallId"],
                            "content": redact_sensitive_text(
                                prune_tool_result(
                                    json.dumps(tr["result"], default=str),
                                    prune_threshold,
                                )
                            ),
                        }
                        for tr in tool_results
                    ],
                }
            )

        # Loop detection
        for tc in llm_response.tool_calls:
            h = _hash_input(tc.name, tc.input)
            recent_hashes.append(h)
            if len(recent_hashes) > LOOP_WINDOW:
                recent_hashes.pop(0)

        counts: dict[str, int] = {}
        for h in recent_hashes:
            counts[h] = counts.get(h, 0) + 1
        max_repeat = max(counts.values()) if counts else 0

        if max_repeat >= LOOP_THRESHOLD:
            tel_loop_detected.inc()
            nudge_count += 1
            # #74 fix: hard-stop after 2 nudges — the model isn't self-correcting
            if nudge_count >= 2:
                break
            nudge_msg = (
                "You appear to be repeating the same tool call. "
                "Try a different approach or respond with your final answer."
            )
            if is_openai_compat(config.provider):
                messages.append({"role": "system", "content": nudge_msg})
            else:
                messages.append(
                    {"role": "user", "content": f"[System] {nudge_msg}"}
                )
            recent_hashes.clear()

        # Context compression (using auxiliary model)
        comp_cfg = config.compression or CompressionConfig()
        if comp_cfg.enabled and config.aux_api_key:
            compressed_messages, was_compressed, compression_usage = await compress_if_needed(
                messages,
                api_key=config.aux_api_key,
                model=config.aux_model,
                provider=config.aux_provider,
                base_url=config.aux_base_url,
                message_threshold=comp_cfg.message_threshold,
                keep_first=comp_cfg.keep_first,
                keep_last=comp_cfg.keep_last,
                workspace_dir=input.workspace_dir,
                workspace_id=input.tool_context.workspace_id if input.tool_context else None,  # #71 fix
            )
            accumulated_usage = _add_usage(accumulated_usage, compression_usage)
            if was_compressed:
                tel_compression.inc()
                messages.clear()
                messages.extend(compressed_messages)
                await on_progress(
                    HarnessProgressEvent(
                        status="RUNNING",
                        message="Context compressed to stay within limits",
                        metadata={
                            "phase": "context.compressed",
                            "iteration": iterations,
                        },
                    )
                )

    # Exhausted iterations or hard timeout — optionally get a final text summary.
    # Hard timeout: return a canned message immediately to avoid running past the deadline.
    # Iteration budget: call _ensure_final_text (30s timeout, logged fallback) so a hung
    # provider can't stall the task indefinitely. Reuses the same guarded call path as
    # the no-tool-calls branch above.
    final_text = ""
    if timed_out:
        final_text = "Agent loop reached hard timeout before completing."
    else:
        tel_timeout.labels(type="iterations").inc()  # #57 fix: track iteration budget exhaustion
        final_text, final_usage = await _ensure_final_text(config, messages, input.system_prompt)
        accumulated_usage = _add_usage(accumulated_usage, final_usage)

    return AgentLoopResult(
        final_text=final_text,
        tool_call_count=tool_call_count,
        iterations=iterations + 1,
        outputs=outputs,
        input_requests=input.tool_context.input_requests if input.tool_context else [],
        tool_usage=tool_usage,
        token_usage=accumulated_usage.to_dict(),
        execution_trace=trace_spans,
    )
