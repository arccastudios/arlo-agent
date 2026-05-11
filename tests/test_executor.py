"""Tests for TwoSlotExecutor."""

import asyncio

import pytest

from arlo_runtime.executor import BACKGROUND_QUEUE_CAPACITY, TwoSlotExecutor


# ------------------------------------------------------------------
# Classification
# ------------------------------------------------------------------


class TestClassify:
    def test_user_message_is_foreground(self):
        assert TwoSlotExecutor.classify({"origin": "user_message"}) == "foreground"

    def test_missing_origin_is_foreground(self):
        assert TwoSlotExecutor.classify({}) == "foreground"

    def test_webhook_is_background(self):
        assert TwoSlotExecutor.classify({"origin": "webhook"}) == "background"

    def test_scheduled_is_background(self):
        assert TwoSlotExecutor.classify({"origin": "scheduled"}) == "background"

    def test_delegation_is_foreground(self):
        assert TwoSlotExecutor.classify({"origin": "delegation"}) == "foreground"


# ------------------------------------------------------------------
# Foreground slot
# ------------------------------------------------------------------


class TestForeground:
    @pytest.mark.asyncio
    async def test_accept_foreground_task(self):
        ex = TwoSlotExecutor()
        done = asyncio.Event()

        async def execute(data):
            done.set()

        accepted, code = await ex.submit(
            {"runId": "fg-1", "origin": "user_message"}, execute
        )
        assert accepted is True
        assert code == 202

        await asyncio.wait_for(done.wait(), timeout=2.0)

    @pytest.mark.asyncio
    async def test_reject_second_foreground_409(self):
        ex = TwoSlotExecutor()
        blocker = asyncio.Event()

        async def slow(data):
            await blocker.wait()

        ok1, code1 = await ex.submit(
            {"runId": "fg-1", "origin": "user_message"}, slow
        )
        assert code1 == 202

        ok2, code2 = await ex.submit(
            {"runId": "fg-2", "origin": "user_message"}, slow
        )
        assert ok2 is False
        assert code2 == 409

        blocker.set()
        await asyncio.sleep(0.05)

    @pytest.mark.asyncio
    async def test_foreground_slot_freed_after_completion(self):
        ex = TwoSlotExecutor()
        done = asyncio.Event()

        async def fast(data):
            done.set()

        await ex.submit({"runId": "fg-1", "origin": "user_message"}, fast)
        await asyncio.wait_for(done.wait(), timeout=2.0)
        await asyncio.sleep(0.05)  # let finally block run

        # Slot should be free now
        ok, code = await ex.submit(
            {"runId": "fg-2", "origin": "user_message"}, fast
        )
        assert code == 202

    @pytest.mark.asyncio
    async def test_foreground_slot_freed_after_error(self):
        ex = TwoSlotExecutor()

        async def failing(data):
            raise RuntimeError("boom")

        await ex.submit({"runId": "fg-1", "origin": "user_message"}, failing)
        await asyncio.sleep(0.1)  # let task complete + finally

        ok, code = await ex.submit(
            {"runId": "fg-2", "origin": "user_message"}, failing
        )
        assert code == 202


# ------------------------------------------------------------------
# Background slot
# ------------------------------------------------------------------


class TestBackground:
    @pytest.mark.asyncio
    async def test_background_task_queued(self):
        ex = TwoSlotExecutor()
        results = []

        async def execute(data):
            results.append(data["runId"])

        ex.start_background_worker(execute)

        ok, code = await ex.submit(
            {"runId": "bg-1", "origin": "webhook"}, execute
        )
        assert ok is True
        assert code == 202

        await asyncio.sleep(0.2)
        assert "bg-1" in results

        await ex.shutdown()

    @pytest.mark.asyncio
    async def test_background_fifo_order(self):
        ex = TwoSlotExecutor()
        blocker = asyncio.Event()
        results = []

        async def execute(data):
            if data["runId"] == "bg-0":
                await blocker.wait()
            results.append(data["runId"])

        ex.start_background_worker(execute)

        # First task blocks the worker
        await ex.submit({"runId": "bg-0", "origin": "webhook"}, execute)
        await asyncio.sleep(0.05)

        # Queue 3 more
        for i in range(1, 4):
            await ex.submit(
                {"runId": f"bg-{i}", "origin": "webhook"}, execute
            )

        blocker.set()
        await asyncio.sleep(0.5)

        assert results == ["bg-0", "bg-1", "bg-2", "bg-3"]

        await ex.shutdown()

    @pytest.mark.asyncio
    async def test_background_queue_full_returns_503(self):
        ex = TwoSlotExecutor()
        blocker = asyncio.Event()

        async def slow(data):
            await blocker.wait()

        ex.start_background_worker(slow)

        # Fill the queue (worker takes first one, so we need capacity + 1)
        for i in range(BACKGROUND_QUEUE_CAPACITY + 1):
            await ex.submit(
                {"runId": f"bg-{i}", "origin": "webhook"}, slow
            )

        # Next one should be rejected
        ok, code = await ex.submit(
            {"runId": "overflow", "origin": "webhook"}, slow
        )
        assert ok is False
        assert code == 503

        blocker.set()
        await ex.shutdown()


# ------------------------------------------------------------------
# Concurrent foreground + background
# ------------------------------------------------------------------


class TestConcurrency:
    @pytest.mark.asyncio
    async def test_foreground_and_background_run_concurrently(self):
        ex = TwoSlotExecutor()
        fg_running = asyncio.Event()
        bg_running = asyncio.Event()
        both_ran = asyncio.Event()

        async def fg_task(data):
            fg_running.set()
            await asyncio.wait_for(bg_running.wait(), timeout=2.0)
            both_ran.set()

        async def bg_task(data):
            bg_running.set()
            await asyncio.wait_for(fg_running.wait(), timeout=2.0)

        ex.start_background_worker(bg_task)

        await ex.submit(
            {"runId": "fg", "origin": "user_message"}, fg_task
        )
        await ex.submit(
            {"runId": "bg", "origin": "webhook"}, bg_task
        )

        # Both should signal each other within the timeout
        await asyncio.wait_for(both_ran.wait(), timeout=3.0)

        await ex.shutdown()


# ------------------------------------------------------------------
# Cancellation
# ------------------------------------------------------------------


class TestCancellation:
    @pytest.mark.asyncio
    async def test_cancel_running_foreground(self):
        ex = TwoSlotExecutor()
        started = asyncio.Event()

        async def long_task(data):
            started.set()
            await asyncio.sleep(10)

        await ex.submit(
            {"runId": "fg-1", "origin": "user_message"}, long_task
        )
        await asyncio.wait_for(started.wait(), timeout=2.0)

        assert ex.cancel("fg-1") is True
        assert ex.is_cancelled("fg-1") is True

        await ex.shutdown()

    @pytest.mark.asyncio
    async def test_cancel_queued_background_task(self):
        ex = TwoSlotExecutor()
        blocker = asyncio.Event()
        results = []

        async def execute(data):
            if data["runId"] == "bg-0":
                await blocker.wait()
            results.append(data["runId"])

        ex.start_background_worker(execute)

        # bg-0 blocks the worker
        await ex.submit({"runId": "bg-0", "origin": "webhook"}, execute)
        await asyncio.sleep(0.05)

        # Queue bg-1 and bg-2
        await ex.submit({"runId": "bg-1", "origin": "webhook"}, execute)
        await ex.submit({"runId": "bg-2", "origin": "webhook"}, execute)

        # Cancel bg-1 before it runs
        assert ex.cancel("bg-1") is True

        blocker.set()
        await asyncio.sleep(0.5)

        # bg-1 should have been skipped
        assert results == ["bg-0", "bg-2"]

        await ex.shutdown()

    def test_cancel_unknown_task(self):
        ex = TwoSlotExecutor()
        assert ex.cancel("nonexistent") is False


# ------------------------------------------------------------------
# Status
# ------------------------------------------------------------------


class TestStatus:
    def test_idle_status(self):
        ex = TwoSlotExecutor()
        s = ex.status()
        assert s["foreground"]["busy"] is False
        assert s["foreground"]["runId"] is None
        assert s["background"]["busy"] is False
        assert s["background"]["queueDepth"] == 0
        assert s["background"]["queueCapacity"] == BACKGROUND_QUEUE_CAPACITY

    @pytest.mark.asyncio
    async def test_busy_foreground_status(self):
        ex = TwoSlotExecutor()
        started = asyncio.Event()

        async def hold(data):
            started.set()
            await asyncio.sleep(10)

        await ex.submit({"runId": "fg-1", "origin": "user_message"}, hold)
        await asyncio.wait_for(started.wait(), timeout=2.0)

        s = ex.status()
        assert s["foreground"]["busy"] is True
        assert s["foreground"]["runId"] == "fg-1"

        await ex.shutdown()


# ------------------------------------------------------------------
# Shutdown
# ------------------------------------------------------------------


class TestShutdown:
    @pytest.mark.asyncio
    async def test_shutdown_rejects_new_tasks(self):
        ex = TwoSlotExecutor()
        await ex.shutdown()

        ok, code = await ex.submit(
            {"runId": "late", "origin": "user_message"},
            lambda d: asyncio.sleep(0),
        )
        assert ok is False
        assert code == 503
