"""Two-slot executor — foreground + background task routing.

Foreground slot: user-facing, latency-sensitive (reject 409 if busy).
Background slot: webhooks, cron, delegation (asyncio.Queue, reject 503 if full).
Classification based on origin field.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Awaitable, Callable, Literal

from . import telemetry as tel

logger = logging.getLogger("arlo_runtime")

BACKGROUND_QUEUE_CAPACITY = 20


def _uid(data: dict[str, Any]) -> str:
    """Extract userId from payload for logging. Never log full UUID at scale —
    first 8 chars is enough for correlation without being a privacy concern."""
    uid = data.get("userId") or data.get("user_id") or ""
    return uid[:8] if uid else "unknown"


class TwoSlotExecutor:
    def __init__(self) -> None:
        self._foreground_task: asyncio.Task[None] | None = None
        self._foreground_run_id: str | None = None
        # #65 fix: multiple background workers share one queue.
        # Two workers prevent a long scheduled job from starving webhook runs.
        self._background_run_ids: set[str] = set()
        self._background_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(
            maxsize=BACKGROUND_QUEUE_CAPACITY
        )
        self._queued_run_ids: set[str] = set()
        self._cancelled: set[str] = set()
        self._shutting_down: bool = False
        self._background_worker_tasks: list[asyncio.Task[None]] = []

    # ------------------------------------------------------------------
    # Classification
    # ------------------------------------------------------------------

    @staticmethod
    def classify(data: dict[str, Any]) -> Literal["foreground", "background"]:
        origin = data.get("origin") or "user_message"
        if origin in ("webhook", "scheduled"):
            return "background"
        # #67 fix: unknown origins default to background — don't risk blocking the foreground slot
        if origin not in ("user_message", "discord"):
            return "background"
        return "foreground"

    # ------------------------------------------------------------------
    # Submit
    # ------------------------------------------------------------------

    async def submit(
        self,
        data: dict[str, Any],
        execute_fn: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> tuple[bool, int]:
        """Route task to foreground or background slot.

        Returns (accepted, http_status_code).
        """
        if self._shutting_down:
            return False, 503

        slot = self.classify(data)
        run_id = data.get("runId") or data.get("run_id") or ""
        origin = data.get("origin") or "user_message"
        uid = _uid(data)

        if slot == "foreground":
            if self._foreground_run_id is not None:
                logger.warning(
                    "executor.rejected",
                    extra={
                        "slot": "foreground", "reason": "busy",
                        "run_id": run_id, "uid": uid, "origin": origin,
                        "blocked_by": self._foreground_run_id,
                    },
                )
                tel.executor_rejected.labels(reason="fg_busy").inc()
                return False, 409

            self._foreground_run_id = run_id
            self._foreground_task = asyncio.create_task(
                self._run_foreground(run_id, data, execute_fn)
            )
            tel.executor_slot_busy.labels(slot="foreground").set(1)
            logger.info(
                "executor.accepted",
                extra={"slot": "foreground", "run_id": run_id, "uid": uid, "origin": origin},
            )
            return True, 202

        # Background — enqueue
        try:
            self._background_queue.put_nowait(data)
            if run_id:
                self._queued_run_ids.add(run_id)  # #65 fix: track for cancel without _queue access
            logger.info(
                "executor.accepted",
                extra={
                    "slot": "background", "run_id": run_id, "uid": uid,
                    "origin": origin, "queue_depth": self._background_queue.qsize(),
                },
            )
            return True, 202
        except asyncio.QueueFull:
            logger.warning(
                "executor.rejected",
                extra={
                    "slot": "background", "reason": "queue_full",
                    "run_id": run_id, "uid": uid, "origin": origin,
                    "queue_depth": BACKGROUND_QUEUE_CAPACITY,
                },
            )
            tel.executor_rejected.labels(reason="bg_full").inc()
            return False, 503

    # ------------------------------------------------------------------
    # Foreground runner
    # ------------------------------------------------------------------

    async def _run_foreground(
        self,
        run_id: str,
        data: dict[str, Any],
        execute_fn: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        origin = data.get("origin") or "user_message"
        uid = _uid(data)
        started = time.monotonic()
        logger.info(
            "executor.start",
            extra={"slot": "foreground", "run_id": run_id, "uid": uid, "origin": origin},
        )
        try:
            await execute_fn(data)
            duration_s = round(time.monotonic() - started, 1)
            logger.info(
                "executor.complete",
                extra={
                    "slot": "foreground", "run_id": run_id, "uid": uid,
                    "origin": origin, "duration_s": duration_s,
                },
            )
        except Exception as exc:
            duration_s = round(time.monotonic() - started, 1)
            logger.error(
                "executor.error",
                extra={
                    "slot": "foreground", "run_id": run_id, "uid": uid,
                    "origin": origin, "duration_s": duration_s, "error": str(exc),
                },
            )
        finally:
            self._foreground_run_id = None
            self._foreground_task = None
            self._cancelled.discard(run_id)
            tel.executor_slot_busy.labels(slot="foreground").set(0)

    # ------------------------------------------------------------------
    # Background worker
    # ------------------------------------------------------------------

    def start_background_workers(
        self,
        execute_fn: Callable[[dict[str, Any]], Awaitable[None]],
        count: int = 2,
    ) -> None:
        """Start `count` background workers sharing a single queue.

        Two workers prevent a long scheduled job from starving incoming
        webhook runs that would otherwise queue behind it.
        """
        for worker_id in range(count):
            task = asyncio.create_task(
                self._background_worker_loop(execute_fn, worker_id)
            )
            self._background_worker_tasks.append(task)

    # Backward-compatible alias kept so existing test fixtures don't break.
    def start_background_worker(
        self,
        execute_fn: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        self.start_background_workers(execute_fn, count=2)

    async def _background_worker_loop(
        self,
        execute_fn: Callable[[dict[str, Any]], Awaitable[None]],
        worker_id: int = 0,
    ) -> None:
        slot_label = f"background-{worker_id}"
        logger.info("Background worker %d started", worker_id)
        while not self._shutting_down:
            try:
                data = await asyncio.wait_for(
                    self._background_queue.get(), timeout=1.0
                )
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

            run_id = data.get("runId") or data.get("run_id") or ""
            self._queued_run_ids.discard(run_id)

            origin = data.get("origin") or "unknown"
            uid = _uid(data)

            if run_id in self._cancelled:
                logger.info(
                    "executor.skipped",
                    extra={
                        "slot": slot_label, "reason": "cancelled",
                        "run_id": run_id, "uid": uid, "origin": origin,
                    },
                )
                self._cancelled.discard(run_id)
                continue

            self._background_run_ids.add(run_id)
            started = time.monotonic()
            tel.executor_slot_busy.labels(slot="background").set(len(self._background_run_ids))
            tel.executor_queue_depth.set(self._background_queue.qsize())
            logger.info(
                "executor.start",
                extra={
                    "slot": slot_label, "run_id": run_id, "uid": uid,
                    "origin": origin, "queue_depth": self._background_queue.qsize(),
                    "active_background": len(self._background_run_ids),
                },
            )
            try:
                await execute_fn(data)
                duration_s = round(time.monotonic() - started, 1)
                logger.info(
                    "executor.complete",
                    extra={
                        "slot": slot_label, "run_id": run_id, "uid": uid,
                        "origin": origin, "duration_s": duration_s,
                    },
                )
            except Exception as exc:
                duration_s = round(time.monotonic() - started, 1)
                logger.error(
                    "executor.error",
                    extra={
                        "slot": slot_label, "run_id": run_id, "uid": uid,
                        "origin": origin, "duration_s": duration_s, "error": str(exc),
                    },
                )
            finally:
                self._background_run_ids.discard(run_id)
                self._cancelled.discard(run_id)
                tel.executor_slot_busy.labels(slot="background").set(len(self._background_run_ids))

        logger.info("Background worker %d stopped", worker_id)

    # ------------------------------------------------------------------
    # Cancellation
    # ------------------------------------------------------------------

    def cancel(self, run_id: str) -> bool:
        """Mark a task for cancellation. Returns True if the task was found."""
        if run_id == self._foreground_run_id:
            self._cancelled.add(run_id)
            logger.info("executor.cancel", extra={"slot": "foreground", "run_id": run_id})
            return True
        if run_id in self._background_run_ids:
            self._cancelled.add(run_id)
            logger.info("executor.cancel", extra={"slot": "background", "run_id": run_id, "state": "active"})
            return True
        if run_id in self._queued_run_ids:
            self._cancelled.add(run_id)
            logger.info("executor.cancel", extra={"slot": "background", "run_id": run_id, "state": "queued"})
            return True
        logger.warning("executor.cancel_not_found", extra={"run_id": run_id})
        return False

    def is_cancelled(self, run_id: str) -> bool:
        return run_id in self._cancelled

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    def status(self) -> dict[str, Any]:
        return {
            "foreground": {
                "busy": self._foreground_run_id is not None,
                "runId": self._foreground_run_id,
            },
            "background": {
                "activeCount": len(self._background_run_ids),
                "activeRunIds": list(self._background_run_ids),
                "queueDepth": self._background_queue.qsize(),
                "queueCapacity": BACKGROUND_QUEUE_CAPACITY,
            },
        }

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    async def shutdown(self) -> None:
        self._shutting_down = True

        if self._foreground_task and not self._foreground_task.done():
            self._foreground_task.cancel()
            try:
                await self._foreground_task
            except asyncio.CancelledError:
                pass

        for worker_task in self._background_worker_tasks:
            if not worker_task.done():
                worker_task.cancel()
                try:
                    await worker_task
                except asyncio.CancelledError:
                    pass
        self._background_worker_tasks.clear()

        self._foreground_run_id = None
        self._background_run_ids.clear()
        logger.info("Executor shutdown complete")
