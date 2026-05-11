"""Tests for post-task reflection."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from arlo_runtime.agent.reflection import (
    maybe_reflect,
    should_reflect,
)
from arlo_runtime.config import ReflectionConfig


# ---------------------------------------------------------------------------
# should_reflect trigger conditions
# ---------------------------------------------------------------------------


class TestShouldReflect:
    """user_message turns ALWAYS reflect (no size threshold) — those are
    the turns that contain new user info worth learning. Background
    origins keep the size threshold to avoid Haiku waste on noisy
    automated firings (webhooks every minute, etc.)."""

    # --- user_message: always reflects regardless of size ---
    def test_user_message_reflects_even_when_trivial(self):
        # The original "skip trivial" path was throwing away exactly the
        # turns we want to learn from ("I worked at Microsoft" → 0 tools).
        assert should_reflect(tool_call_count=0, iterations=1, instruction="hi", origin="user_message")

    def test_user_message_reflects_with_tools(self):
        assert should_reflect(tool_call_count=5, iterations=1, instruction="hi", origin="user_message")

    def test_user_message_reflects_long_instruction(self):
        long = "x" * 250
        assert should_reflect(tool_call_count=0, iterations=1, instruction=long, origin="user_message")

    # --- background origins: keep size threshold to avoid noise ---
    def test_background_below_threshold_skips(self):
        assert not should_reflect(tool_call_count=0, iterations=1, instruction="webhook payload", origin="webhook")

    def test_background_above_threshold_reflects(self):
        # Big webhook task with substantial work — worth reflecting on.
        assert should_reflect(tool_call_count=10, iterations=5, instruction="x" * 50, origin="webhook")

    def test_scheduled_below_threshold_skips(self):
        assert not should_reflect(tool_call_count=0, iterations=1, instruction="cron", origin="scheduled")

    def test_delegation_below_threshold_skips(self):
        assert not should_reflect(tool_call_count=0, iterations=1, instruction="x", origin="delegation")

    # --- config-level disable still wins ---
    def test_disabled_via_config(self):
        cfg = ReflectionConfig(enabled=False)
        assert not should_reflect(tool_call_count=10, iterations=5, instruction="hi", origin="user_message", reflection_config=cfg)

    def test_custom_thresholds_only_apply_to_background(self):
        # Custom thresholds bind background origins; user_message bypasses them.
        cfg = ReflectionConfig(min_tool_calls=10, min_iterations=10, min_instruction_length=1000)
        assert not should_reflect(tool_call_count=5, iterations=3, instruction="hi", origin="webhook", reflection_config=cfg)
        assert should_reflect(tool_call_count=10, iterations=1, instruction="hi", origin="webhook", reflection_config=cfg)
        # user_message ignores thresholds entirely
        assert should_reflect(tool_call_count=0, iterations=1, instruction="hi", origin="user_message", reflection_config=cfg)


# ---------------------------------------------------------------------------
# maybe_reflect integration
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reflect_runs_on_trivial_user_message(workspace_dir, env_vars):
    """user_message turns ALWAYS reflect — even a one-iteration chatty
    turn might carry "I worked at Microsoft", which we want to learn."""
    with patch("arlo_runtime.agent.reflection._call_reflection_model", new_callable=AsyncMock) as mock_haiku:
        mock_haiku.return_value = []
        await maybe_reflect(
            instruction="hello",
            conversation=[],
            tool_call_count=1,
            iterations=1,
            final_text="Hi there!",
            origin="user_message",
            workspace_dir=workspace_dir,
            api_key="test-key",
        )
        mock_haiku.assert_called_once()


@pytest.mark.asyncio
async def test_reflect_skips_trivial_background_task(workspace_dir, env_vars):
    """Background turn below the size threshold skips — avoids Haiku
    waste on noisy automated firings (webhooks every minute)."""
    with patch("arlo_runtime.agent.reflection._call_reflection_model") as mock_haiku:
        await maybe_reflect(
            instruction="webhook payload",
            conversation=[],
            tool_call_count=0,
            iterations=1,
            final_text="ack",
            origin="webhook",
            workspace_dir=workspace_dir,
        )
        mock_haiku.assert_not_called()


@pytest.mark.asyncio
async def test_reflect_runs_on_substantial_background_task(workspace_dir, env_vars):
    """Background turn above the threshold still reflects — substantial
    automated work can produce learnings worth saving."""
    with patch("arlo_runtime.agent.reflection._call_reflection_model", new_callable=AsyncMock) as mock_haiku:
        mock_haiku.return_value = []
        await maybe_reflect(
            instruction="webhook payload",
            conversation=[],
            tool_call_count=10,
            iterations=5,
            final_text="Processed webhook",
            origin="webhook",
            workspace_dir=workspace_dir,
            api_key="test-key",
        )
        mock_haiku.assert_called_once()


@pytest.mark.asyncio
async def test_reflect_calls_haiku_on_substantial_task(workspace_dir, env_vars):
    """Tasks meeting threshold should call Haiku and save facts."""
    mock_facts = ["User prefers newsletters under 300 words", "User dislikes bullet points"]

    with patch("arlo_runtime.agent.reflection._call_reflection_model", new_callable=AsyncMock) as mock_haiku:
        mock_haiku.return_value = mock_facts

        with patch("arlo_runtime.agent.reflection.save_extracted_facts", new_callable=AsyncMock) as mock_save:
            mock_save.return_value = 2

            await maybe_reflect(
                instruction="Write me a newsletter about patience, keep it under 300 words, no bullet points",
                conversation=[
                    {"role": "user", "content": "Write me a newsletter about patience"},
                    {"role": "assistant", "content": "Here is your newsletter..."},
                ],
                tool_call_count=5,
                iterations=3,
                final_text="Here is your newsletter about patience...",
                origin="user_message",
                workspace_dir=workspace_dir,
                api_key="test-key",
            )

            mock_haiku.assert_called_once()
            mock_save.assert_called_once_with(
                mock_facts,
                workspace_dir,
                source="reflection",
                workspace_id=None,
            )


@pytest.mark.asyncio
async def test_reflect_handles_haiku_failure(workspace_dir, env_vars):
    """Haiku failure should not raise — best-effort."""
    with patch("arlo_runtime.agent.reflection._call_reflection_model", new_callable=AsyncMock) as mock_haiku:
        mock_haiku.side_effect = Exception("API timeout")

        # Should not raise
        await maybe_reflect(
            instruction="do something complex with many steps involved",
            conversation=[],
            tool_call_count=5,
            iterations=3,
            final_text="Done",
            origin="user_message",
            workspace_dir=workspace_dir,
            api_key="test-key",
        )


@pytest.mark.asyncio
async def test_reflect_skips_without_api_key(workspace_dir, env_vars):
    """Missing api_key should skip without error."""
    with patch("arlo_runtime.agent.reflection._call_reflection_model") as mock_haiku:
        await maybe_reflect(
            instruction="a " * 200,  # long enough to trigger
            conversation=[],
            tool_call_count=5,
            iterations=3,
            final_text="Done",
            origin="user_message",
            workspace_dir=workspace_dir,
            api_key=None,
        )
        mock_haiku.assert_not_called()


@pytest.mark.asyncio
async def test_reflect_passes_workspace_id_through(workspace_dir, env_vars):
    """Reflection-saved facts inherit the active workspace tag (Phase 3)."""
    with patch("arlo_runtime.agent.reflection._call_reflection_model", new_callable=AsyncMock) as mock_haiku:
        mock_haiku.return_value = ["User worked at Microsoft"]
        with patch("arlo_runtime.agent.reflection.save_extracted_facts", new_callable=AsyncMock) as mock_save:
            mock_save.return_value = 1
            await maybe_reflect(
                instruction="I used to work at Microsoft",
                conversation=[],
                tool_call_count=0,
                iterations=1,
                final_text="Cool, what was that like?",
                origin="user_message",
                workspace_dir=workspace_dir,
                api_key="test-key",
                workspace_id="ws-test-mem",
            )
            mock_save.assert_called_once_with(
                ["User worked at Microsoft"],
                workspace_dir,
                source="reflection",
                workspace_id="ws-test-mem",
            )


@pytest.mark.asyncio
async def test_reflect_empty_haiku_response(workspace_dir, env_vars):
    """Haiku returning [] should result in 0 saves."""
    with patch("arlo_runtime.agent.reflection._call_reflection_model", new_callable=AsyncMock) as mock_haiku:
        mock_haiku.return_value = []

        with patch("arlo_runtime.agent.reflection.save_extracted_facts", new_callable=AsyncMock) as mock_save:
            await maybe_reflect(
                instruction="do something",
                conversation=[],
                tool_call_count=5,
                iterations=3,
                final_text="Done",
                origin="user_message",
                workspace_dir=workspace_dir,
                api_key="test-key",
            )
            # save_extracted_facts should not be called with empty list
            mock_save.assert_not_called()
