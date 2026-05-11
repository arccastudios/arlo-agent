"""Main entry point — port of vps-runtime/src/index.ts."""

from __future__ import annotations

import asyncio
import logging
import signal
import sys
from typing import Any

import uvicorn

from .config import RuntimeConfig, load_runtime_config
from .cp_client import CPClientError, ControlPlaneClient
from .executor import TwoSlotExecutor
from .job_runner import RuntimeJobFailure, RuntimeJobSuccess, run_runtime_job
from .logging_config import configure_logging
from .server import create_app
from .telemetry import task_outcome as tel_task_outcome
from .tools.skills import discover_skills
from .types import HarnessProgressEvent, normalize_job_payload
from .workspace.bootstrap import bootstrap_workspace

logger = logging.getLogger("arlo_runtime")


async def main() -> None:
    """Boot the runtime: workspace -> register -> heartbeat -> serve."""
    # Phase 1: JSON logging without runtime_id (config not loaded yet)
    configure_logging()

    config = load_runtime_config()

    # Phase 2: JSON logging with runtime_id for fleet-wide attribution
    configure_logging(runtime_id=config.runtime_id)

    # 1. Bootstrap workspace
    bootstrap_workspace(config.workspace_dir)

    # 2. Create CP client
    client = ControlPlaneClient(
        base_url=config.control_plane_base_url,
        internal_token=config.internal_callback_token,
    )

    # 3. Discover skills
    skills = discover_skills(config.skill_dirs or [])

    # 4. Register with CP
    await client.register_runtime(
        runtime_id=config.runtime_id,
        name=config.runtime_name,
        base_url=config.base_url,
        eligible_skills=[s.name for s in skills],
    )
    logger.info("Registered with CP as %s", config.runtime_id)

    # 5. Start heartbeat
    heartbeat_task = asyncio.create_task(
        _heartbeat_loop(client, config)
    )

    # 6. Create executor
    executor = TwoSlotExecutor()

    async def execute_task(data: dict[str, Any]) -> None:
        payload = normalize_job_payload(data, config.runtime_id)
        run_id = payload.run_id
        slot = executor.classify(data)
        provider = payload.routing.primary.provider if payload.routing else "unknown"
        model = payload.routing.primary.model if payload.routing else "unknown"
        logger.info(
            "Task received",
            extra={"run_id": run_id, "slot": slot, "provider": provider, "model": model},
        )

        async def notify_progress(
            event_or_kwargs: HarnessProgressEvent | dict[str, Any],
        ) -> None:
            """Best-effort progress notification."""
            if isinstance(event_or_kwargs, HarnessProgressEvent):
                event = event_or_kwargs
            else:
                event = HarnessProgressEvent(**event_or_kwargs)
            try:
                await client.progress(
                    run_id,
                    runtime_id=config.runtime_id,
                    status=event.status,
                    step_id=event.step_id,
                    message=event.message,
                    metadata=event.metadata,
                )
            except Exception as exc:
                logger.warning("progress callback failed (non-fatal): %s", exc)

        async def notify_tool_call(
            *,
            step_id: str,
            tool_id: str,
            phase: str,
            args: dict[str, Any] | None = None,
            result: Any = None,
            error: str | None = None,
            metadata: dict[str, Any] | None = None,
        ) -> None:
            """Best-effort tool-call notification. Mirrors notify_progress error handling."""
            try:
                await client.tool_call(
                    run_id,
                    step_id=step_id,
                    tool_id=tool_id,
                    phase=phase,
                    args=args,
                    result=result,
                    error=error,
                    metadata=metadata,
                )
            except Exception as exc:
                logger.warning("tool_call callback failed (non-fatal): %s", exc)

        async def notify_interim_message(
            *,
            text: str,
            iteration: int,
            metadata: dict[str, Any] | None = None,
        ) -> None:
            """Best-effort interim-message notification. Must never fail the task."""
            try:
                await client.interim_message(
                    run_id,
                    text=text,
                    iteration=iteration,
                    metadata=metadata,
                )
            except Exception as exc:
                logger.warning("interim_message callback failed (non-fatal): %s", exc)

        try:
            await notify_progress(
                HarnessProgressEvent(
                    status="RUNNING",
                    message="VPS runtime accepted task",
                    metadata={"jobId": payload.job_id},
                )
            )

            result = await run_runtime_job(
                payload,
                config,
                on_progress=notify_progress,
                on_tool_call=notify_tool_call,
                on_interim_message=notify_interim_message,
                is_cancelled=lambda: executor.is_cancelled(run_id),
            )

            logger.info(
                "Task completed",
                extra={"run_id": run_id, "summary": result.summary[:80]},
            )

            await _notify_with_retry(
                lambda: client.complete(
                    run_id,
                    runtime_id=config.runtime_id,
                    summary=result.summary,
                    outputs=result.outputs,
                )
            )

        except Exception as error:
            failure = _normalize_failure(error)
            tel_task_outcome.labels(status="failed").inc()
            logger.error(
                "Task failed",
                extra={
                    "run_id": run_id,
                    "error_code": failure["code"],
                    "error": failure["message"],
                },
            )

            await _notify_with_retry(
                lambda: client.failed(
                    run_id,
                    runtime_id=config.runtime_id,
                    error=failure["message"],
                    failed_step_id=failure.get("failed_step_id"),
                    retryable=failure["retryable"],
                    details={"code": failure["code"], **(failure.get("details") or {})},
                )
            )

    # 7. Start background worker
    executor.start_background_worker(execute_task)

    # 8. Create FastAPI app
    app = create_app(
        internal_token=config.internal_callback_token,
        executor=executor,
        on_execute=execute_task,
        workspace_dir=config.workspace_dir,
    )

    # 9. Run uvicorn
    uv_config = uvicorn.Config(
        app,
        host="0.0.0.0",
        port=config.http_port,
        log_level="info",
        log_config=None,  # Preserve our JSON logging setup
    )
    server = uvicorn.Server(uv_config)

    # Graceful shutdown
    loop = asyncio.get_event_loop()

    def _shutdown_handler() -> None:
        logger.info("Shutting down...")
        heartbeat_task.cancel()
        asyncio.create_task(executor.shutdown())
        server.should_exit = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, _shutdown_handler)

    logger.info("HTTP server starting on port %d", config.http_port)
    await server.serve()

    # Cleanup
    heartbeat_task.cancel()
    await executor.shutdown()
    await client.close()


async def _heartbeat_loop(
    client: ControlPlaneClient, config: RuntimeConfig
) -> None:
    """Send heartbeats every N seconds, re-register on 404."""
    while True:
        await asyncio.sleep(config.heartbeat_seconds)
        try:
            await client.heartbeat(config.runtime_id)
        except Exception as exc:
            msg = str(exc)
            logger.warning("Heartbeat failed: %s", msg)
            if "404" in msg:
                try:
                    skills = discover_skills(config.skill_dirs or [])
                    await client.register_runtime(
                        runtime_id=config.runtime_id,
                        name=config.runtime_name,
                        base_url=config.base_url,
                        eligible_skills=[s.name for s in skills],
                    )
                    logger.info("Re-registered after heartbeat 404")
                except Exception as reg_exc:
                    logger.error("Re-registration failed: %s", reg_exc)


async def _notify_with_retry(fn: Any, max_attempts: int = 3) -> None:
    """Retry a transient CP callback failure with exponential backoff.

    CPClientError (4xx) is re-raised immediately — permanent errors must not
    be retried. All other failures (5xx, network) get up to max_attempts tries
    with 2^attempt second delays (2s, 4s, ..., capped at 30s).
    """
    for attempt in range(1, max_attempts + 1):
        try:
            await fn()
            return
        except CPClientError:
            raise  # permanent — don't retry
        except Exception as exc:
            logger.warning(
                "CP notify attempt %d/%d failed: %s",
                attempt,
                max_attempts,
                exc,
            )
            if attempt < max_attempts:
                await asyncio.sleep(min(2 ** attempt, 30))


def _normalize_failure(error: Any) -> dict[str, Any]:
    if isinstance(error, RuntimeJobFailure):
        return {
            "code": error.code,
            "message": error.message,
            "retryable": error.retryable,
            "failed_step_id": error.failed_step_id,
            "details": error.details,
        }
    if isinstance(error, Exception):
        return {
            "code": "RUNTIME_ERROR",
            "message": str(error),
            "retryable": False,
        }
    return {
        "code": "RUNTIME_ERROR",
        "message": str(error),
        "retryable": False,
    }
