"""Async HTTP client for Control Plane callbacks."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx

logger = logging.getLogger("arlo_runtime")


class CPClientError(Exception):
    """4xx response from the Control Plane — permanent, must not be retried."""


class ControlPlaneClient:
    """Mirrors vps-runtime/src/control-plane-client.ts."""

    def __init__(self, base_url: str, internal_token: str) -> None:
        self._base_url = base_url.rstrip("/")
        self._token = internal_token
        self._client = httpx.AsyncClient(timeout=10.0)

    async def close(self) -> None:
        await self._client.aclose()

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    async def register_runtime(
        self,
        *,
        runtime_id: str,
        name: str,
        base_url: str,
        eligible_skills: list[str] | None = None,
    ) -> None:
        await self._post(
            "/internal/runtime/register",
            {
                "runtimeId": runtime_id,
                "name": name,
                "type": "vps",
                "status": "online",
                "baseUrl": base_url,
                "capabilities": {
                    "execTypes": ["shell"],
                    "availableBins": ["bash"],
                    "availableEnv": ["PATH"],
                    "os": "linux",
                    "persistent": True,
                    "eligibleSkills": eligible_skills or [],
                    "maxConcurrentTasks": 2,
                    "maxTaskDuration": 900,
                },
            },
        )

    async def heartbeat(self, runtime_id: str) -> None:
        await self._post(
            "/internal/runtime/heartbeat",
            {"runtimeId": runtime_id, "status": "online"},
        )

    async def progress(
        self,
        run_id: str,
        *,
        runtime_id: str,
        status: str,
        step_id: str | None = None,
        message: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        payload: dict[str, Any] = {"runtimeId": runtime_id, "status": status}
        if step_id is not None:
            payload["stepId"] = step_id
        if message is not None:
            payload["message"] = message
        if metadata is not None:
            payload["metadata"] = metadata
        await self._post(f"/internal/runs/{run_id}/progress", payload)

    async def tool_call(
        self,
        run_id: str,
        *,
        step_id: str,
        tool_id: str,
        phase: str,  # "REQUESTED" | "COMPLETED" | "FAILED"
        args: dict[str, Any] | None = None,
        result: Any = None,
        error: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        payload: dict[str, Any] = {
            "stepId": step_id,
            "toolId": tool_id,
            "phase": phase,
        }
        if args is not None:
            payload["args"] = args
        if result is not None:
            payload["result"] = result
        if error is not None:
            payload["error"] = error
        if metadata is not None:
            payload["metadata"] = metadata
        await self._post(f"/internal/runs/{run_id}/tool-calls", payload)

    async def interim_message(
        self,
        run_id: str,
        *,
        text: str,
        iteration: int,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Emit interim agent narration to CP.

        Creates an INTERIM_ASSISTANT_MESSAGE item distinct from the final
        ASSISTANT_MESSAGE produced by /complete. Sent when the model speaks
        during a non-final iteration (text + tool_calls in the same response).
        """
        payload: dict[str, Any] = {"text": text, "iteration": iteration}
        if metadata is not None:
            payload["metadata"] = metadata
        await self._post(f"/internal/runs/{run_id}/messages", payload)

    async def complete(
        self,
        run_id: str,
        *,
        runtime_id: str,
        summary: str | None = None,
        outputs: dict[str, Any] | None = None,
    ) -> None:
        payload: dict[str, Any] = {"runtimeId": runtime_id}
        if summary is not None:
            payload["summary"] = summary
        if outputs is not None:
            payload["outputs"] = outputs
        await self._post(f"/internal/runs/{run_id}/complete", payload)

    async def failed(
        self,
        run_id: str,
        *,
        runtime_id: str,
        error: str,
        failed_step_id: str | None = None,
        retryable: bool = False,
        details: dict[str, Any] | None = None,
    ) -> None:
        payload: dict[str, Any] = {
            "runtimeId": runtime_id,
            "error": error,
            "retryable": retryable,
        }
        if failed_step_id is not None:
            payload["failedStepId"] = failed_step_id
        if details is not None:
            payload["details"] = details
        await self._post(f"/internal/runs/{run_id}/failed", payload)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _post(self, path: str, payload: dict[str, Any]) -> None:
        url = f"{self._base_url}{path}"
        headers = {
            "content-type": "application/json",
            "x-arlo-internal-token": self._token,
        }
        last_err: Exception | None = None

        for attempt in range(1, 4):
            try:
                resp = await self._client.post(url, json=payload, headers=headers)
                if resp.status_code < 400:
                    return
                if resp.status_code < 500:
                    # 4xx — permanent, raise CPClientError to signal no retry
                    raise CPClientError(f"CP POST {path} failed: {resp.status_code} {resp.text}")
                # 5xx — transient, retry
                last_err = RuntimeError(f"CP POST {path} server error: {resp.status_code} {resp.text}")
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                last_err = exc

            if attempt < 3:
                logger.warning(
                    "cp_client POST %s attempt %d failed, retrying in %.1fs: %s",
                    path, attempt, attempt * 0.5, last_err,
                )
                await asyncio.sleep(attempt * 0.5)

        raise last_err or RuntimeError(f"CP POST {path} failed after 3 attempts")
