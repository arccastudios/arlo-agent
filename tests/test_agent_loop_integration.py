"""Integration tests for the agent loop with mocked LLM providers.

Tests the actual run_agent_loop() function end-to-end with mock providers,
verifying message formatting, tool dispatch, loop detection, budget warnings,
ensureFinalText, and max iteration exhaustion.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from arlo_runtime.agent.loop import AgentLoopConfig, AgentLoopInput, run_agent_loop
from arlo_runtime.agent.providers import LLMResponse, ToolCall
from arlo_runtime.tools.registry import HarnessTool, ToolContext


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_config(provider: str = "anthropic", max_iterations: int = 25) -> AgentLoopConfig:
    return AgentLoopConfig(
        provider=provider,
        model="test-model",
        api_key="test-key",
        max_iterations=max_iterations,
        tool_result_prune_threshold=6_000,
    )


async def _noop_progress(_event: Any) -> None:
    """Async no-op progress handler (the loop awaits on_progress)."""
    pass


def _make_input(
    tools: list[HarnessTool] | None = None,
    user_message: str = "Hello",
    system_prompt: str = "You are helpful.",
    conversation_history: list[dict[str, str]] | None = None,
    on_progress: Any = None,
) -> AgentLoopInput:
    return AgentLoopInput(
        system_prompt=system_prompt,
        user_message=user_message,
        tools=tools or [],
        conversation_history=conversation_history,
        on_progress=on_progress or _noop_progress,
    )


async def _echo_run(input_data: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    """Simple echo tool: returns its input."""
    return {"echoed": input_data.get("text", "")}


def _make_echo_tool() -> HarnessTool:
    return HarnessTool(
        id="test.echo",
        description="Echoes input text back.",
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
        run=_echo_run,
    )


async def _failing_run(input_data: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    raise RuntimeError("Tool exploded!")


def _make_failing_tool() -> HarnessTool:
    return HarnessTool(
        id="test.fail",
        description="Always fails.",
        parameters={"type": "object", "properties": {}},
        run=_failing_run,
    )


def _text_only_response(text: str, provider: str = "anthropic") -> LLMResponse:
    """Build an LLMResponse with text only (no tool calls)."""
    if provider == "anthropic":
        raw = {
            "role": "assistant",
            "content": [{"type": "text", "text": text}],
        }
    else:
        raw = {"role": "assistant", "content": text}
    return LLMResponse(text_content=text, tool_calls=[], raw_assistant_message=raw)


def _tool_call_response(
    text: str | None,
    tool_name: str,
    tool_input: dict[str, Any],
    tool_call_id: str = "tc-1",
    provider: str = "anthropic",
) -> LLMResponse:
    """Build an LLMResponse that includes a tool call."""
    tc = ToolCall(id=tool_call_id, name=tool_name, input=tool_input)
    if provider == "anthropic":
        content_blocks: list[dict[str, Any]] = []
        if text:
            content_blocks.append({"type": "text", "text": text})
        content_blocks.append({
            "type": "tool_use",
            "id": tool_call_id,
            "name": tool_name,
            "input": tool_input,
        })
        raw = {"role": "assistant", "content": content_blocks}
    else:
        raw = {
            "role": "assistant",
            "content": text or "",
            "tool_calls": [
                {
                    "id": tool_call_id,
                    "function": {
                        "name": tool_name,
                        "arguments": json.dumps(tool_input),
                    },
                }
            ],
        }
    return LLMResponse(text_content=text, tool_calls=[tc], raw_assistant_message=raw)


# ---------------------------------------------------------------------------
# Tests: Basic flow — text only
# ---------------------------------------------------------------------------

class TestBasicTextResponse:

    @pytest.mark.asyncio
    async def test_anthropic_text_only(self):
        """LLM returns text, no tool calls -> loop returns immediately."""
        mock_anthropic = AsyncMock(
            return_value=_text_only_response("Hello back!", "anthropic")
        )
        config = _make_config("anthropic")
        inp = _make_input()

        with patch("arlo_runtime.agent.loop.call_anthropic", mock_anthropic), \
             patch("arlo_runtime.agent.loop.compress_if_needed", new_callable=AsyncMock, return_value=([], False)):
            result = await run_agent_loop(config, inp)

        assert result.final_text == "Hello back!"
        assert result.tool_call_count == 0
        assert result.iterations == 1
        mock_anthropic.assert_called_once()

    @pytest.mark.asyncio
    async def test_openai_text_only(self):
        """OpenAI provider: LLM returns text, no tool calls."""
        mock_openai = AsyncMock(
            return_value=_text_only_response("Hi from OpenAI", "openai")
        )
        config = _make_config("openai")
        inp = _make_input()

        with patch("arlo_runtime.agent.loop.call_openai", mock_openai), \
             patch("arlo_runtime.agent.loop.compress_if_needed", new_callable=AsyncMock, return_value=([], False)):
            result = await run_agent_loop(config, inp)

        assert result.final_text == "Hi from OpenAI"
        assert result.tool_call_count == 0
        assert result.iterations == 1
        mock_openai.assert_called_once()


# ---------------------------------------------------------------------------
# Tests: Tool call flow
# ---------------------------------------------------------------------------

class TestToolCallFlow:

    @pytest.mark.asyncio
    async def test_anthropic_tool_call_then_text(self):
        """Anthropic: tool call -> tool runs -> second call returns text."""
        echo_tool = _make_echo_tool()
        call_count = 0

        async def mock_anthropic(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                # First call: request tool use (sanitized name)
                return _tool_call_response(
                    "Let me echo that.",
                    "test_echo",  # sanitized: dots -> underscores
                    {"text": "world"},
                    "tc-abc",
                    "anthropic",
                )
            else:
                return _text_only_response("Echo result received.", "anthropic")

        config = _make_config("anthropic")
        inp = _make_input(tools=[echo_tool])

        with patch("arlo_runtime.agent.loop.call_anthropic", mock_anthropic), \
             patch("arlo_runtime.agent.loop.compress_if_needed", new_callable=AsyncMock, return_value=([], False)):
            result = await run_agent_loop(config, inp)

        assert result.final_text == "Echo result received."
        assert result.tool_call_count == 1
        assert result.iterations == 2
        # Check output was stored
        assert any("echoed" in str(v) for v in result.outputs.values())

    @pytest.mark.asyncio
    async def test_openai_tool_call_then_text(self):
        """OpenAI: tool call -> tool runs -> second call returns text."""
        echo_tool = _make_echo_tool()
        call_count = 0

        async def mock_openai(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                # OpenAI uses original tool name (dots preserved)
                return _tool_call_response(
                    "Let me echo.",
                    "test.echo",
                    {"text": "hello"},
                    "tc-oai-1",
                    "openai",
                )
            else:
                return _text_only_response("Got the echo.", "openai")

        config = _make_config("openai")
        inp = _make_input(tools=[echo_tool])

        with patch("arlo_runtime.agent.loop.call_openai", mock_openai), \
             patch("arlo_runtime.agent.loop.compress_if_needed", new_callable=AsyncMock, return_value=([], False)):
            result = await run_agent_loop(config, inp)

        assert result.final_text == "Got the echo."
        assert result.tool_call_count == 1
        assert result.iterations == 2

    @pytest.mark.asyncio
    async def test_tool_error_is_captured(self):
        """When a tool raises, error result is returned to the LLM."""
        fail_tool = _make_failing_tool()
        call_count = 0

        async def mock_anthropic(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return _tool_call_response(
                    None, "test_fail", {}, "tc-err", "anthropic"
                )
            else:
                return _text_only_response("Tool failed, sorry.", "anthropic")

        config = _make_config("anthropic")
        inp = _make_input(tools=[fail_tool])

        with patch("arlo_runtime.agent.loop.call_anthropic", mock_anthropic), \
             patch("arlo_runtime.agent.loop.compress_if_needed", new_callable=AsyncMock, return_value=([], False)):
            result = await run_agent_loop(config, inp)

        assert result.final_text == "Tool failed, sorry."
        assert result.tool_call_count == 1
        # Verify the error was recorded in outputs
        output_values = list(result.outputs.values())
        assert any("error" in v for v in output_values)
        assert any("Tool exploded!" in str(v) for v in output_values)


# ---------------------------------------------------------------------------
# Tests: Message formatting verification
# ---------------------------------------------------------------------------

class TestMessageFormatting:

    @pytest.mark.asyncio
    async def test_anthropic_tool_result_format(self):
        """Anthropic tool results use role=user with tool_result content blocks."""
        echo_tool = _make_echo_tool()
        captured_messages: list[Any] = []
        call_count = 0

        async def mock_anthropic(api_key, model, messages, tools, system_prompt, max_output_tokens=4096):
            nonlocal call_count
            call_count += 1
            captured_messages.append(list(messages))
            if call_count == 1:
                return _tool_call_response(
                    "Calling echo.", "test_echo", {"text": "hi"}, "tc-fmt-1", "anthropic"
                )
            else:
                return _text_only_response("Done.", "anthropic")

        config = _make_config("anthropic")
        inp = _make_input(tools=[echo_tool])

        with patch("arlo_runtime.agent.loop.call_anthropic", mock_anthropic), \
             patch("arlo_runtime.agent.loop.compress_if_needed", new_callable=AsyncMock, return_value=([], False)):
            await run_agent_loop(config, inp)

        # The second call should have tool results in the messages
        assert len(captured_messages) >= 2
        second_call_msgs = captured_messages[1]

        # Find the tool_result message
        tool_result_msgs = [
            m for m in second_call_msgs
            if isinstance(m, dict) and m.get("role") == "user"
            and isinstance(m.get("content"), list)
            and any(
                isinstance(b, dict) and b.get("type") == "tool_result"
                for b in m["content"]
            )
        ]
        assert len(tool_result_msgs) == 1
        tr_msg = tool_result_msgs[0]
        assert tr_msg["role"] == "user"
        blocks = tr_msg["content"]
        assert len(blocks) >= 1
        assert blocks[0]["type"] == "tool_result"
        assert blocks[0]["tool_use_id"] == "tc-fmt-1"
        # Content should be JSON string
        content = json.loads(blocks[0]["content"])
        assert content["echoed"] == "hi"

    @pytest.mark.asyncio
    async def test_openai_tool_result_format(self):
        """OpenAI tool results use role=tool with tool_call_id."""
        echo_tool = _make_echo_tool()
        captured_messages: list[Any] = []
        call_count = 0

        async def mock_openai(api_key, model, messages, tools, max_output_tokens=4096):
            nonlocal call_count
            call_count += 1
            captured_messages.append(list(messages))
            if call_count == 1:
                return _tool_call_response(
                    "Calling echo.", "test.echo", {"text": "hi"}, "tc-oai-fmt", "openai"
                )
            else:
                return _text_only_response("Done.", "openai")

        config = _make_config("openai")
        inp = _make_input(tools=[echo_tool])

        with patch("arlo_runtime.agent.loop.call_openai", mock_openai), \
             patch("arlo_runtime.agent.loop.compress_if_needed", new_callable=AsyncMock, return_value=([], False)):
            await run_agent_loop(config, inp)

        assert len(captured_messages) >= 2
        second_call_msgs = captured_messages[1]

        # Find the tool result message
        tool_result_msgs = [
            m for m in second_call_msgs
            if isinstance(m, dict) and m.get("role") == "tool"
        ]
        assert len(tool_result_msgs) == 1
        tr_msg = tool_result_msgs[0]
        assert tr_msg["role"] == "tool"
        assert tr_msg["tool_call_id"] == "tc-oai-fmt"
        content = json.loads(tr_msg["content"])
        assert content["echoed"] == "hi"

    @pytest.mark.asyncio
    async def test_anthropic_system_prompt_not_in_messages(self):
        """For Anthropic, the system prompt is NOT in messages (it's a separate param)."""
        captured_messages: list[Any] = []

        async def mock_anthropic(api_key, model, messages, tools, system_prompt, max_output_tokens=4096):
            captured_messages.append(list(messages))
            return _text_only_response("OK", "anthropic")

        config = _make_config("anthropic")
        inp = _make_input(system_prompt="Be helpful.")

        with patch("arlo_runtime.agent.loop.call_anthropic", mock_anthropic), \
             patch("arlo_runtime.agent.loop.compress_if_needed", new_callable=AsyncMock, return_value=([], False)):
            await run_agent_loop(config, inp)

        msgs = captured_messages[0]
        # No system message in Anthropic messages
        assert not any(m.get("role") == "system" for m in msgs)
        # Should have user message
        assert any(m.get("role") == "user" for m in msgs)

    @pytest.mark.asyncio
    async def test_openai_system_prompt_in_messages(self):
        """For OpenAI, the system prompt IS the first message."""
        captured_messages: list[Any] = []

        async def mock_openai(api_key, model, messages, tools, max_output_tokens=4096):
            captured_messages.append(list(messages))
            return _text_only_response("OK", "openai")

        config = _make_config("openai")
        inp = _make_input(system_prompt="Be helpful.")

        with patch("arlo_runtime.agent.loop.call_openai", mock_openai), \
             patch("arlo_runtime.agent.loop.compress_if_needed", new_callable=AsyncMock, return_value=([], False)):
            await run_agent_loop(config, inp)

        msgs = captured_messages[0]
        assert msgs[0]["role"] == "system"
        assert msgs[0]["content"] == "Be helpful."


# ---------------------------------------------------------------------------
# Tests: Unknown tool handling
# ---------------------------------------------------------------------------

class TestUnknownTool:

    @pytest.mark.asyncio
    async def test_unknown_tool_returns_error(self):
        """LLM calls a tool that doesn't exist -> error returned, loop continues."""
        call_count = 0

        async def mock_anthropic(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return _tool_call_response(
                    None, "nonexistent_tool", {"a": 1}, "tc-unk", "anthropic"
                )
            else:
                return _text_only_response("I'll try something else.", "anthropic")

        config = _make_config("anthropic")
        inp = _make_input(tools=[])  # no tools registered

        with patch("arlo_runtime.agent.loop.call_anthropic", mock_anthropic), \
             patch("arlo_runtime.agent.loop.compress_if_needed", new_callable=AsyncMock, return_value=([], False)):
            result = await run_agent_loop(config, inp)

        assert result.final_text == "I'll try something else."
        # tool_call_count should be 0 because unknown tool is not counted
        assert result.tool_call_count == 0
        assert result.iterations == 2


# ---------------------------------------------------------------------------
# Tests: Budget warnings
# ---------------------------------------------------------------------------

class TestBudgetWarnings:

    @pytest.mark.asyncio
    async def test_budget_warning_near_end(self):
        """Near the iteration limit, _budget_warning appears in tool results."""
        echo_tool = _make_echo_tool()
        captured_messages: list[Any] = []
        call_count = 0
        max_iter = 5

        async def mock_anthropic(api_key, model, messages, tools, system_prompt, max_output_tokens=4096):
            nonlocal call_count
            call_count += 1
            captured_messages.append(list(messages))
            if call_count <= max_iter - 1:
                return _tool_call_response(
                    None, "test_echo", {"text": f"call-{call_count}"},
                    f"tc-{call_count}", "anthropic"
                )
            else:
                return _text_only_response("Final answer.", "anthropic")

        config = _make_config("anthropic", max_iterations=max_iter)
        inp = _make_input(tools=[echo_tool])

        with patch("arlo_runtime.agent.loop.call_anthropic", mock_anthropic), \
             patch("arlo_runtime.agent.loop.compress_if_needed", new_callable=AsyncMock, return_value=([], False)):
            result = await run_agent_loop(config, inp)

        assert result.final_text == "Final answer."

        # With max_iterations=5, budget warnings fire when remaining<=3:
        #   iteration 1: remaining=3 -> warning (tool result appears in captured_messages[2])
        #   iteration 2: remaining=2 -> warning (tool result appears in captured_messages[3])
        #   iteration 3: remaining=1 -> warning (tool result appears in captured_messages[4])
        # We check messages from call index 2 onward. Each call's messages
        # accumulate, so we look at the LAST tool_result message (the newest one).
        found_budget_warnings = 0
        for msgs in captured_messages[2:]:
            tool_result_msgs = [
                m for m in msgs
                if isinstance(m, dict) and m.get("role") == "user"
                and isinstance(m.get("content"), list)
                and any(
                    isinstance(b, dict) and b.get("type") == "tool_result"
                    for b in m["content"]
                )
            ]
            if tool_result_msgs:
                # The last tool_result message is the one from the most recent iteration
                last_tr_msg = tool_result_msgs[-1]
                for block in last_tr_msg["content"]:
                    if block.get("type") == "tool_result":
                        content = json.loads(block["content"])
                        if "_budget_warning" in content:
                            found_budget_warnings += 1

        assert found_budget_warnings >= 2, (
            f"Expected at least 2 budget warnings in late iterations, got {found_budget_warnings}"
        )


# ---------------------------------------------------------------------------
# Tests: Loop detection
# ---------------------------------------------------------------------------

class TestLoopDetection:

    @pytest.mark.asyncio
    async def test_repeated_tool_calls_trigger_nudge(self):
        """Same tool call 3+ times in a window -> nudge message injected."""
        echo_tool = _make_echo_tool()
        captured_messages: list[Any] = []
        call_count = 0

        async def mock_anthropic(api_key, model, messages, tools, system_prompt, max_output_tokens=4096):
            nonlocal call_count
            call_count += 1
            captured_messages.append(list(messages))
            if call_count <= 3:
                # Same tool call repeated 3 times
                return _tool_call_response(
                    None, "test_echo", {"text": "same"},
                    f"tc-loop-{call_count}", "anthropic"
                )
            else:
                return _text_only_response("Breaking out of loop.", "anthropic")

        config = _make_config("anthropic", max_iterations=10)
        inp = _make_input(tools=[echo_tool])

        with patch("arlo_runtime.agent.loop.call_anthropic", mock_anthropic), \
             patch("arlo_runtime.agent.loop.compress_if_needed", new_callable=AsyncMock, return_value=([], False)):
            result = await run_agent_loop(config, inp)

        assert result.final_text == "Breaking out of loop."

        # After the 3rd repeated call, a nudge message should have been injected.
        # Check the messages on the 4th call (index 3).
        assert len(captured_messages) >= 4
        fourth_call_msgs = captured_messages[3]
        nudge_msgs = [
            m for m in fourth_call_msgs
            if isinstance(m, dict)
            and m.get("role") == "user"
            and isinstance(m.get("content"), str)
            and "repeating the same tool call" in m["content"]
        ]
        assert len(nudge_msgs) >= 1, "Expected a loop-detection nudge message"

    @pytest.mark.asyncio
    async def test_openai_loop_detection_uses_system_role(self):
        """For OpenAI, the loop nudge uses role=system."""
        echo_tool = _make_echo_tool()
        captured_messages: list[Any] = []
        call_count = 0

        async def mock_openai(api_key, model, messages, tools, max_output_tokens=4096):
            nonlocal call_count
            call_count += 1
            captured_messages.append(list(messages))
            if call_count <= 3:
                return _tool_call_response(
                    None, "test.echo", {"text": "same"},
                    f"tc-loop-oai-{call_count}", "openai"
                )
            else:
                return _text_only_response("Done.", "openai")

        config = _make_config("openai", max_iterations=10)
        inp = _make_input(tools=[echo_tool])

        with patch("arlo_runtime.agent.loop.call_openai", mock_openai), \
             patch("arlo_runtime.agent.loop.compress_if_needed", new_callable=AsyncMock, return_value=([], False)):
            result = await run_agent_loop(config, inp)

        assert len(captured_messages) >= 4
        fourth_call_msgs = captured_messages[3]
        nudge_msgs = [
            m for m in fourth_call_msgs
            if isinstance(m, dict)
            and m.get("role") == "system"
            and "repeating the same tool call" in m.get("content", "")
        ]
        assert len(nudge_msgs) >= 1, "Expected OpenAI loop nudge with role=system"


# ---------------------------------------------------------------------------
# Tests: ensureFinalText
# ---------------------------------------------------------------------------

class TestEnsureFinalText:

    @pytest.mark.asyncio
    async def test_empty_text_triggers_final_call(self):
        """When LLM returns no tool calls but empty text, _ensure_final_text fires."""
        call_count = 0

        async def mock_anthropic(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                # Return empty text, no tool calls
                raw = {"role": "assistant", "content": [{"type": "text", "text": ""}]}
                return LLMResponse(
                    text_content="", tool_calls=[], raw_assistant_message=raw
                )
            else:
                # The ensureFinalText call
                return _text_only_response("Here is my final answer.", "anthropic")

        config = _make_config("anthropic")
        inp = _make_input()

        with patch("arlo_runtime.agent.loop.call_anthropic", mock_anthropic), \
             patch("arlo_runtime.agent.loop.compress_if_needed", new_callable=AsyncMock, return_value=([], False)):
            result = await run_agent_loop(config, inp)

        assert result.final_text == "Here is my final answer."
        assert call_count == 2  # Original call + ensureFinalText

    @pytest.mark.asyncio
    async def test_ensure_final_text_fallback_on_error(self):
        """If _ensure_final_text fails, returns 'Done.'"""
        call_count = 0

        async def mock_anthropic(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raw = {"role": "assistant", "content": [{"type": "text", "text": "  "}]}
                return LLMResponse(
                    text_content="  ", tool_calls=[], raw_assistant_message=raw
                )
            else:
                raise RuntimeError("LLM broke")

        config = _make_config("anthropic")
        inp = _make_input()

        with patch("arlo_runtime.agent.loop.call_anthropic", mock_anthropic), \
             patch("arlo_runtime.agent.loop.compress_if_needed", new_callable=AsyncMock, return_value=([], False)):
            result = await run_agent_loop(config, inp)

        assert result.final_text == "Done."

    @pytest.mark.asyncio
    async def test_none_text_triggers_final_call(self):
        """When LLM returns None text_content (no tool calls), ensureFinalText fires."""
        call_count = 0

        async def mock_anthropic(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raw = {"role": "assistant", "content": []}
                return LLMResponse(
                    text_content=None, tool_calls=[], raw_assistant_message=raw
                )
            else:
                return _text_only_response("Recovered final text.", "anthropic")

        config = _make_config("anthropic")
        inp = _make_input()

        with patch("arlo_runtime.agent.loop.call_anthropic", mock_anthropic), \
             patch("arlo_runtime.agent.loop.compress_if_needed", new_callable=AsyncMock, return_value=([], False)):
            result = await run_agent_loop(config, inp)

        assert result.final_text == "Recovered final text."


# ---------------------------------------------------------------------------
# Tests: Max iterations exhaustion
# ---------------------------------------------------------------------------

class TestMaxIterationsExhaustion:

    @pytest.mark.asyncio
    async def test_exhausted_iterations_makes_final_call(self):
        """Loop runs until max_iterations, then makes one final no-tools call."""
        max_iter = 3
        call_count = 0

        async def mock_anthropic(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            # Always return tool calls to exhaust the budget
            if call_count <= max_iter:
                return _tool_call_response(
                    None, "test_echo", {"text": f"iter-{call_count}"},
                    f"tc-exhaust-{call_count}", "anthropic"
                )
            else:
                # Final call after exhaustion (no tools)
                return _text_only_response("Ran out of iterations.", "anthropic")

        echo_tool = _make_echo_tool()
        config = _make_config("anthropic", max_iterations=max_iter)
        inp = _make_input(tools=[echo_tool])

        with patch("arlo_runtime.agent.loop.call_anthropic", mock_anthropic), \
             patch("arlo_runtime.agent.loop.compress_if_needed", new_callable=AsyncMock, return_value=([], False)):
            result = await run_agent_loop(config, inp)

        assert result.final_text == "Ran out of iterations."
        assert result.tool_call_count == max_iter
        # call_count = max_iter (loop) + 1 (final call)
        assert call_count == max_iter + 1

    @pytest.mark.asyncio
    async def test_exhausted_iterations_error_fallback(self):
        """If the final call after exhaustion fails, returns fallback text."""
        max_iter = 2
        call_count = 0

        async def mock_anthropic(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count <= max_iter:
                return _tool_call_response(
                    None, "test_echo", {"text": "go"},
                    f"tc-ef-{call_count}", "anthropic"
                )
            else:
                raise RuntimeError("Final call failed")

        echo_tool = _make_echo_tool()
        config = _make_config("anthropic", max_iterations=max_iter)
        inp = _make_input(tools=[echo_tool])

        with patch("arlo_runtime.agent.loop.call_anthropic", mock_anthropic), \
             patch("arlo_runtime.agent.loop.compress_if_needed", new_callable=AsyncMock, return_value=([], False)):
            result = await run_agent_loop(config, inp)

        assert "failed to produce" in result.final_text

    @pytest.mark.asyncio
    async def test_openai_exhausted_iterations(self):
        """OpenAI provider also handles max iteration exhaustion correctly."""
        max_iter = 2
        call_count = 0

        async def mock_openai(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count <= max_iter:
                return _tool_call_response(
                    None, "test.echo", {"text": "go"},
                    f"tc-oai-ex-{call_count}", "openai"
                )
            else:
                return _text_only_response("OpenAI final after exhaustion.", "openai")

        echo_tool = _make_echo_tool()
        config = _make_config("openai", max_iterations=max_iter)
        inp = _make_input(tools=[echo_tool])

        with patch("arlo_runtime.agent.loop.call_openai", mock_openai), \
             patch("arlo_runtime.agent.loop.compress_if_needed", new_callable=AsyncMock, return_value=([], False)):
            result = await run_agent_loop(config, inp)

        assert result.final_text == "OpenAI final after exhaustion."
        assert result.tool_call_count == max_iter


# ---------------------------------------------------------------------------
# Tests: Conversation history
# ---------------------------------------------------------------------------

class TestConversationHistory:

    @pytest.mark.asyncio
    async def test_history_included_in_messages(self):
        """Conversation history is prepended to messages."""
        captured_messages: list[Any] = []

        async def mock_anthropic(api_key, model, messages, tools, system_prompt, max_output_tokens=4096):
            captured_messages.append(list(messages))
            return _text_only_response("OK", "anthropic")

        config = _make_config("anthropic")
        history = [
            {"role": "user", "content": "Previous question"},
            {"role": "assistant", "content": "Previous answer"},
        ]
        inp = _make_input(conversation_history=history)

        with patch("arlo_runtime.agent.loop.call_anthropic", mock_anthropic), \
             patch("arlo_runtime.agent.loop.compress_if_needed", new_callable=AsyncMock, return_value=([], False)):
            await run_agent_loop(config, inp)

        msgs = captured_messages[0]
        assert msgs[0]["role"] == "user"
        assert msgs[0]["content"] == "Previous question"
        assert msgs[1]["role"] == "assistant"
        assert msgs[1]["content"] == "Previous answer"
        assert msgs[2]["role"] == "user"
        assert msgs[2]["content"] == "Hello"  # the current user message


# ---------------------------------------------------------------------------
# Tests: Progress callback
# ---------------------------------------------------------------------------

class TestProgressCallbacks:

    @pytest.mark.asyncio
    async def test_progress_events_emitted(self):
        """Progress events are emitted for tool start and completion."""
        echo_tool = _make_echo_tool()
        progress_events: list[Any] = []
        call_count = 0

        async def on_progress(event):
            progress_events.append(event)

        async def mock_anthropic(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return _tool_call_response(
                    None, "test_echo", {"text": "hi"}, "tc-prog", "anthropic"
                )
            else:
                return _text_only_response("Done.", "anthropic")

        config = _make_config("anthropic")
        inp = _make_input(tools=[echo_tool], on_progress=on_progress)

        with patch("arlo_runtime.agent.loop.call_anthropic", mock_anthropic), \
             patch("arlo_runtime.agent.loop.compress_if_needed", new_callable=AsyncMock, return_value=([], False)):
            await run_agent_loop(config, inp)

        statuses = [e.status for e in progress_events]
        assert "RUNNING" in statuses
        assert "COMPLETED" in statuses

        # Verify phase metadata
        phases = [e.metadata.get("phase") for e in progress_events if e.metadata]
        assert "tool.started" in phases
        assert "tool.completed" in phases


# ---------------------------------------------------------------------------
# Tests: Sanitized tool name resolution
# ---------------------------------------------------------------------------

class TestSanitizedToolNames:

    @pytest.mark.asyncio
    async def test_anthropic_resolves_sanitized_name(self):
        """Anthropic uses sanitized names (dots->underscores), loop resolves them."""
        echo_tool = _make_echo_tool()  # id = "test.echo"
        call_count = 0

        async def mock_anthropic(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                # Use sanitized name "test_echo" (as Anthropic would send)
                return _tool_call_response(
                    None, "test_echo", {"text": "sanitized"},
                    "tc-san", "anthropic"
                )
            else:
                return _text_only_response("Resolved.", "anthropic")

        config = _make_config("anthropic")
        inp = _make_input(tools=[echo_tool])

        with patch("arlo_runtime.agent.loop.call_anthropic", mock_anthropic), \
             patch("arlo_runtime.agent.loop.compress_if_needed", new_callable=AsyncMock, return_value=([], False)):
            result = await run_agent_loop(config, inp)

        assert result.tool_call_count == 1
        # The output key should use the canonical tool.id
        assert any("test.echo" in k for k in result.outputs.keys())

    @pytest.mark.asyncio
    async def test_openai_resolves_original_name(self):
        """OpenAI uses original names (with dots), loop resolves them."""
        echo_tool = _make_echo_tool()
        call_count = 0

        async def mock_openai(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return _tool_call_response(
                    None, "test.echo", {"text": "original"},
                    "tc-orig", "openai"
                )
            else:
                return _text_only_response("Resolved.", "openai")

        config = _make_config("openai")
        inp = _make_input(tools=[echo_tool])

        with patch("arlo_runtime.agent.loop.call_openai", mock_openai), \
             patch("arlo_runtime.agent.loop.compress_if_needed", new_callable=AsyncMock, return_value=([], False)):
            result = await run_agent_loop(config, inp)

        assert result.tool_call_count == 1
        assert any("test.echo" in k for k in result.outputs.keys())


# ---------------------------------------------------------------------------
# Tests: Multiple tool calls in one response
# ---------------------------------------------------------------------------

class TestMultipleToolCalls:

    @pytest.mark.asyncio
    async def test_multiple_tool_calls_in_single_response(self):
        """LLM returns multiple tool calls in one response, all are executed."""
        echo_tool = _make_echo_tool()
        call_count = 0

        async def mock_anthropic(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                tc1 = ToolCall(id="tc-m1", name="test_echo", input={"text": "first"})
                tc2 = ToolCall(id="tc-m2", name="test_echo", input={"text": "second"})
                raw = {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "tc-m1", "name": "test_echo", "input": {"text": "first"}},
                        {"type": "tool_use", "id": "tc-m2", "name": "test_echo", "input": {"text": "second"}},
                    ],
                }
                return LLMResponse(
                    text_content=None, tool_calls=[tc1, tc2], raw_assistant_message=raw
                )
            else:
                return _text_only_response("Both done.", "anthropic")

        config = _make_config("anthropic")
        inp = _make_input(tools=[echo_tool])

        with patch("arlo_runtime.agent.loop.call_anthropic", mock_anthropic), \
             patch("arlo_runtime.agent.loop.compress_if_needed", new_callable=AsyncMock, return_value=([], False)):
            result = await run_agent_loop(config, inp)

        assert result.final_text == "Both done."
        assert result.tool_call_count == 2
        assert len(result.outputs) == 2


# ---------------------------------------------------------------------------
# Tests: Interim message emission (Phase 4)
# ---------------------------------------------------------------------------

class TestInterimMessageEmission:
    """The loop should emit interim narration when the model speaks AND is
    about to use tools in the same iteration — but NEVER on final iterations
    (text only) or silent-tool iterations (no text).
    """

    @pytest.mark.asyncio
    async def test_emits_when_text_and_tools(self):
        """text_content + tool_calls → callback fires with stripped text."""
        echo_tool = _make_echo_tool()
        call_count = 0

        async def mock_anthropic(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return _tool_call_response(
                    "Sure, let me echo that.",
                    "test_echo",
                    {"text": "world"},
                    "tc-1",
                    "anthropic",
                )
            return _text_only_response("Done.", "anthropic")

        emissions: list[dict[str, Any]] = []

        async def capture_interim(**kwargs):
            emissions.append(kwargs)

        config = _make_config("anthropic")
        inp = AgentLoopInput(
            system_prompt="You are helpful.",
            user_message="Hello",
            tools=[echo_tool],
            on_progress=_noop_progress,
            on_interim_message=capture_interim,
        )

        with patch("arlo_runtime.agent.loop.call_anthropic", mock_anthropic), \
             patch("arlo_runtime.agent.loop.compress_if_needed", new_callable=AsyncMock, return_value=([], False)):
            await run_agent_loop(config, inp)

        assert len(emissions) == 1, "exactly one interim emitted for iter 0's text + tool_call"
        assert emissions[0]["text"] == "Sure, let me echo that."
        assert emissions[0]["iteration"] == 0
        assert emissions[0]["metadata"]["toolsAboutToFire"] == ["test_echo"]

    @pytest.mark.asyncio
    async def test_does_not_emit_when_only_tools(self):
        """tool_calls without text → no emission (silent tool use)."""
        echo_tool = _make_echo_tool()
        call_count = 0

        async def mock_anthropic(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                # No narration; just a tool call.
                return _tool_call_response(
                    None, "test_echo", {"text": "x"}, "tc-1", "anthropic"
                )
            return _text_only_response("Done.", "anthropic")

        emissions: list[dict[str, Any]] = []

        async def capture_interim(**kwargs):
            emissions.append(kwargs)

        config = _make_config("anthropic")
        inp = AgentLoopInput(
            system_prompt="You are helpful.",
            user_message="Hello",
            tools=[echo_tool],
            on_progress=_noop_progress,
            on_interim_message=capture_interim,
        )

        with patch("arlo_runtime.agent.loop.call_anthropic", mock_anthropic), \
             patch("arlo_runtime.agent.loop.compress_if_needed", new_callable=AsyncMock, return_value=([], False)):
            await run_agent_loop(config, inp)

        assert emissions == [], "no interim when the model doesn't speak"

    @pytest.mark.asyncio
    async def test_does_not_emit_when_only_text_final_iteration(self):
        """text without tool_calls → this is the FINAL iteration; the text
        flows through /complete as ASSISTANT_MESSAGE, not as interim.
        Emitting here would double-post the final response.
        """

        async def mock_anthropic(*args, **kwargs):
            return _text_only_response("Just the answer, no tools.", "anthropic")

        emissions: list[dict[str, Any]] = []

        async def capture_interim(**kwargs):
            emissions.append(kwargs)

        config = _make_config("anthropic")
        inp = AgentLoopInput(
            system_prompt="You are helpful.",
            user_message="What is 2+2?",
            tools=[],
            on_progress=_noop_progress,
            on_interim_message=capture_interim,
        )

        with patch("arlo_runtime.agent.loop.call_anthropic", mock_anthropic), \
             patch("arlo_runtime.agent.loop.compress_if_needed", new_callable=AsyncMock, return_value=([], False)):
            result = await run_agent_loop(config, inp)

        assert result.final_text == "Just the answer, no tools."
        assert emissions == [], "final iteration's text must NOT be emitted as interim"

    @pytest.mark.asyncio
    async def test_strips_whitespace_and_skips_empty(self):
        """Whitespace-only text with tool_calls → no emission (empty after strip)."""
        echo_tool = _make_echo_tool()
        call_count = 0

        async def mock_anthropic(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                # Pure whitespace shouldn't emit.
                return _tool_call_response(
                    "   \n  ", "test_echo", {"text": "x"}, "tc-1", "anthropic"
                )
            return _text_only_response("Done.", "anthropic")

        emissions: list[dict[str, Any]] = []

        async def capture_interim(**kwargs):
            emissions.append(kwargs)

        config = _make_config("anthropic")
        inp = AgentLoopInput(
            system_prompt="You are helpful.",
            user_message="Hello",
            tools=[echo_tool],
            on_progress=_noop_progress,
            on_interim_message=capture_interim,
        )

        with patch("arlo_runtime.agent.loop.call_anthropic", mock_anthropic), \
             patch("arlo_runtime.agent.loop.compress_if_needed", new_callable=AsyncMock, return_value=([], False)):
            await run_agent_loop(config, inp)

        assert emissions == [], "whitespace-only text must not emit an interim"

    @pytest.mark.asyncio
    async def test_emits_on_each_interim_iteration(self):
        """Multi-iteration turn: iter 0 speaks + uses tool, iter 1 speaks +
        uses tool, iter 2 is final. Should emit TWO interims with correct
        iteration numbers.
        """
        echo_tool = _make_echo_tool()
        call_count = 0

        async def mock_anthropic(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return _tool_call_response(
                    "First, let me check.", "test_echo", {"text": "a"}, "tc-1", "anthropic"
                )
            elif call_count == 2:
                return _tool_call_response(
                    "Now the second part.", "test_echo", {"text": "b"}, "tc-2", "anthropic"
                )
            return _text_only_response("All done.", "anthropic")

        emissions: list[dict[str, Any]] = []

        async def capture_interim(**kwargs):
            emissions.append(kwargs)

        config = _make_config("anthropic")
        inp = AgentLoopInput(
            system_prompt="You are helpful.",
            user_message="Do two things.",
            tools=[echo_tool],
            on_progress=_noop_progress,
            on_interim_message=capture_interim,
        )

        with patch("arlo_runtime.agent.loop.call_anthropic", mock_anthropic), \
             patch("arlo_runtime.agent.loop.compress_if_needed", new_callable=AsyncMock, return_value=([], False)):
            await run_agent_loop(config, inp)

        assert len(emissions) == 2, "one interim per iteration where model spoke + used tools"
        assert emissions[0]["text"] == "First, let me check."
        assert emissions[0]["iteration"] == 0
        assert emissions[1]["text"] == "Now the second part."
        assert emissions[1]["iteration"] == 1

    @pytest.mark.asyncio
    async def test_callback_failure_does_not_fail_the_task(self):
        """If the interim callback raises, the loop MUST keep going.
        Agent tasks must never fail because of observability emission.
        """
        echo_tool = _make_echo_tool()
        call_count = 0

        async def mock_anthropic(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return _tool_call_response(
                    "Looking it up.", "test_echo", {"text": "x"}, "tc-1", "anthropic"
                )
            return _text_only_response("Found it.", "anthropic")

        async def exploding_interim(**kwargs):
            raise RuntimeError("CP is down!")

        config = _make_config("anthropic")
        inp = AgentLoopInput(
            system_prompt="You are helpful.",
            user_message="Hello",
            tools=[echo_tool],
            on_progress=_noop_progress,
            on_interim_message=exploding_interim,
        )

        with patch("arlo_runtime.agent.loop.call_anthropic", mock_anthropic), \
             patch("arlo_runtime.agent.loop.compress_if_needed", new_callable=AsyncMock, return_value=([], False)):
            result = await run_agent_loop(config, inp)

        assert result.final_text == "Found it.", "task must complete despite callback failure"
        assert result.tool_call_count == 1
