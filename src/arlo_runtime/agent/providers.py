"""LLM provider calls — port of agent-loop.ts callOpenAI/callAnthropic.

Uses official SDKs instead of raw HTTP.
SDK handles retry with backoff for 429/5xx automatically.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

import anthropic
import openai

logger = logging.getLogger("arlo_runtime")

# Providers that use the OpenAI-compatible chat completions API.
# All other providers are assumed to use the Anthropic Messages API format.
_OPENAI_COMPAT_PROVIDERS = frozenset({"openai", "openrouter"})


def is_openai_compat(provider: str) -> bool:
    """Return True for providers that use the OpenAI-compatible API format."""
    return provider in _OPENAI_COMPAT_PROVIDERS


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_creation_input_tokens": self.cache_creation_input_tokens,
            "cache_read_input_tokens": self.cache_read_input_tokens,
        }


def _add_usage(a: TokenUsage, b: TokenUsage) -> TokenUsage:
    return TokenUsage(
        input_tokens=a.input_tokens + b.input_tokens,
        output_tokens=a.output_tokens + b.output_tokens,
        cache_creation_input_tokens=a.cache_creation_input_tokens + b.cache_creation_input_tokens,
        cache_read_input_tokens=a.cache_read_input_tokens + b.cache_read_input_tokens,
    )


@dataclass
class LLMResponse:
    text_content: str | None
    tool_calls: list[ToolCall]
    raw_assistant_message: Any
    usage: TokenUsage = field(default_factory=TokenUsage)


# Reusable client instances — created lazily per (api_key, base_url) pair.
# Keyed by tuple so the same key can reach different endpoints (e.g. OpenAI + OpenRouter).
_anthropic_clients: dict[str, anthropic.AsyncAnthropic] = {}
_openai_clients: dict[tuple[str, str | None], openai.AsyncOpenAI] = {}


def _get_anthropic_client(api_key: str) -> anthropic.AsyncAnthropic:
    if api_key not in _anthropic_clients:
        _anthropic_clients[api_key] = anthropic.AsyncAnthropic(
            api_key=api_key, timeout=120.0, max_retries=3,
        )
    return _anthropic_clients[api_key]


def _get_openai_client(api_key: str, base_url: str | None = None) -> openai.AsyncOpenAI:
    key = (api_key, base_url)
    if key not in _openai_clients:
        kwargs: dict[str, Any] = {"api_key": api_key, "timeout": 120.0, "max_retries": 3}
        if base_url:
            kwargs["base_url"] = base_url
        if base_url and "openrouter.ai" in base_url:
            kwargs["default_headers"] = {"HTTP-Referer": "https://arlo.ai", "X-Title": "Arlo"}
        _openai_clients[key] = openai.AsyncOpenAI(**kwargs)
    return _openai_clients[key]


async def call_openai(
    api_key: str,
    model: str,
    messages: list[Any],
    tools: list[Any],
    max_output_tokens: int = 4096,
    base_url: str | None = None,
    response_format: dict[str, Any] | None = None,
) -> LLMResponse:
    """Call OpenAI-compatible chat completions API (OpenAI, OpenRouter, etc.)."""
    client = _get_openai_client(api_key, base_url)

    kwargs: dict[str, Any] = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": max_output_tokens,
        "messages": messages,
    }
    if tools:
        kwargs["tools"] = tools
    if response_format:
        kwargs["response_format"] = response_format

    response = await client.chat.completions.create(**kwargs)

    msg = response.choices[0].message
    tool_calls: list[ToolCall] = []
    if msg.tool_calls:
        for tc in msg.tool_calls:
            tool_calls.append(
                ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    input=json.loads(tc.function.arguments),
                )
            )

    usage = TokenUsage()
    if response.usage:
        usage = TokenUsage(
            input_tokens=response.usage.prompt_tokens or 0,
            output_tokens=response.usage.completion_tokens or 0,
        )

    return LLMResponse(
        text_content=msg.content,
        tool_calls=tool_calls,
        raw_assistant_message=msg.model_dump(),
        usage=usage,
    )


async def call_anthropic(
    api_key: str,
    model: str,
    messages: list[Any],
    tools: list[Any],
    system_prompt: str,
    max_output_tokens: int = 4096,
) -> LLMResponse:
    """Call Anthropic messages API."""
    client = _get_anthropic_client(api_key)

    # Filter out system messages (Anthropic uses top-level system param)
    filtered = [m for m in messages if m.get("role") != "system"]

    # Mark system prompt for prompt caching — Anthropic stores it server-side
    # so repeated iterations don't re-count cached tokens toward rate limits.
    system_with_cache = [
        {
            "type": "text",
            "text": system_prompt,
            "cache_control": {"type": "ephemeral"},
        }
    ]

    # Mark the last tool definition for caching — tool schemas are static
    # across iterations, so caching them avoids re-processing each turn.
    cached_tools = tools
    if tools:
        cached_tools = [*tools[:-1], {**tools[-1], "cache_control": {"type": "ephemeral"}}]

    kwargs: dict[str, Any] = {
        "model": model,
        "max_tokens": max_output_tokens,
        "temperature": 0.1,
        "system": system_with_cache,
        "messages": filtered,
    }
    if cached_tools:
        kwargs["tools"] = cached_tools

    response = await client.messages.create(**kwargs)

    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []

    for block in response.content:
        if block.type == "text":
            text_parts.append(block.text)
        elif block.type == "tool_use":
            tool_calls.append(
                ToolCall(
                    id=block.id,
                    name=block.name,
                    input=block.input if isinstance(block.input, dict) else {},
                )
            )

    text_content = "\n".join(text_parts) if text_parts else None

    usage = TokenUsage(
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        cache_creation_input_tokens=getattr(response.usage, "cache_creation_input_tokens", 0) or 0,
        cache_read_input_tokens=getattr(response.usage, "cache_read_input_tokens", 0) or 0,
    )

    return LLMResponse(
        text_content=text_content,
        tool_calls=tool_calls,
        raw_assistant_message={
            "role": "assistant",
            "content": [b.model_dump() for b in response.content],
        },
        usage=usage,
    )


async def call_anthropic_stream(
    api_key: str,
    model: str,
    messages: list[Any],
    tools: list[Any],
    system_prompt: str,
    max_output_tokens: int = 4096,
    *,
    on_text_done: Callable[[str], Awaitable[None]] | None = None,
) -> LLMResponse:
    """Stream Anthropic response. Fires on_text_done(text) the moment the first
    tool_use content block begins — before any tool inputs have finished streaming.
    Returns the same LLMResponse as call_anthropic once the stream ends."""
    client = _get_anthropic_client(api_key)

    filtered = [m for m in messages if m.get("role") != "system"]
    system_with_cache = [
        {"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}
    ]
    cached_tools = tools
    if tools:
        cached_tools = [*tools[:-1], {**tools[-1], "cache_control": {"type": "ephemeral"}}]

    kwargs: dict[str, Any] = {
        "model": model,
        "max_tokens": max_output_tokens,
        "temperature": 0.1,
        "system": system_with_cache,
        "messages": filtered,
    }
    if cached_tools:
        kwargs["tools"] = cached_tools

    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    current_tool_id: str | None = None
    current_tool_name: str | None = None
    current_tool_json: list[str] = []
    text_done_fired = False
    stream_start = time.monotonic()
    first_token_ms: float | None = None

    async with client.messages.stream(**kwargs) as stream:
        async for event in stream:
            if event.type == "content_block_start":
                block = event.content_block
                if block.type == "tool_use":
                    # First tool block starting — emit accumulated text now, before
                    # tool inputs finish streaming. This is what gives the fast "spoke
                    # then acted" feel.
                    if not text_done_fired and on_text_done:
                        text = "".join(text_parts).strip()
                        if text:
                            await on_text_done(text)
                        text_done_fired = True
                    current_tool_id = block.id
                    current_tool_name = block.name
                    current_tool_json = []
            elif event.type == "content_block_delta":
                delta = event.delta
                if delta.type == "text_delta":
                    if first_token_ms is None:
                        first_token_ms = (time.monotonic() - stream_start) * 1000
                    text_parts.append(delta.text)
                elif delta.type == "input_json_delta":
                    current_tool_json.append(delta.partial_json)
            elif event.type == "content_block_stop":
                if current_tool_id is not None:
                    raw_json = "".join(current_tool_json)
                    try:
                        parsed_input = json.loads(raw_json) if raw_json else {}
                    except json.JSONDecodeError:
                        parsed_input = {}
                    tool_calls.append(ToolCall(
                        id=current_tool_id,
                        name=current_tool_name or "",
                        input=parsed_input,
                    ))
                    current_tool_id = None
                    current_tool_name = None
                    current_tool_json = []

        final_message = await stream.get_final_message()

    if first_token_ms is not None:
        logger.info("llm.stream.first_token_ms=%.0f provider=anthropic model=%s",
                    first_token_ms, model)

    text_content = "".join(text_parts).strip() or None

    usage = TokenUsage(
        input_tokens=final_message.usage.input_tokens,
        output_tokens=final_message.usage.output_tokens,
        cache_creation_input_tokens=getattr(final_message.usage, "cache_creation_input_tokens", 0) or 0,
        cache_read_input_tokens=getattr(final_message.usage, "cache_read_input_tokens", 0) or 0,
    )

    return LLMResponse(
        text_content=text_content,
        tool_calls=tool_calls,
        raw_assistant_message={
            "role": "assistant",
            "content": [b.model_dump() for b in final_message.content],
        },
        usage=usage,
    )


async def call_openai_stream(
    api_key: str,
    model: str,
    messages: list[Any],
    tools: list[Any],
    max_output_tokens: int = 4096,
    base_url: str | None = None,
    *,
    on_text_done: Callable[[str], Awaitable[None]] | None = None,
) -> LLMResponse:
    """Stream OpenAI-compatible response. Fires on_text_done(text) the moment
    the first tool_call delta arrives. Returns the same LLMResponse as call_openai."""
    client = _get_openai_client(api_key, base_url)

    kwargs: dict[str, Any] = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": max_output_tokens,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if tools:
        kwargs["tools"] = tools

    text_parts: list[str] = []
    # tool_buffers: index → {id, name, json_fragments}
    tool_buffers: dict[int, dict[str, Any]] = {}
    text_done_fired = False
    stream_start = time.monotonic()
    first_token_ms: float | None = None
    usage_chunk = None

    stream = await client.chat.completions.create(**kwargs)
    async for chunk in stream:
        if not chunk.choices:
            # Final usage-only chunk from stream_options
            if chunk.usage:
                usage_chunk = chunk.usage
            continue

        delta = chunk.choices[0].delta

        if delta.content:
            if first_token_ms is None:
                first_token_ms = (time.monotonic() - stream_start) * 1000
            text_parts.append(delta.content)

        if delta.tool_calls:
            # First tool call delta — fire on_text_done with text accumulated so far
            if not text_done_fired and on_text_done:
                text = "".join(text_parts).strip()
                if text:
                    await on_text_done(text)
                text_done_fired = True

            for tc_delta in delta.tool_calls:
                idx = tc_delta.index
                if idx not in tool_buffers:
                    tool_buffers[idx] = {"id": "", "name": "", "json": []}
                if tc_delta.id:
                    tool_buffers[idx]["id"] = tc_delta.id
                if tc_delta.function:
                    if tc_delta.function.name:
                        tool_buffers[idx]["name"] = tc_delta.function.name
                    if tc_delta.function.arguments:
                        tool_buffers[idx]["json"].append(tc_delta.function.arguments)

        if chunk.usage:
            usage_chunk = chunk.usage

    if first_token_ms is not None:
        logger.info("llm.stream.first_token_ms=%.0f provider=openai_compat model=%s",
                    first_token_ms, model)

    tool_calls: list[ToolCall] = []
    for idx in sorted(tool_buffers):
        buf = tool_buffers[idx]
        raw_json = "".join(buf["json"])
        try:
            parsed_input = json.loads(raw_json) if raw_json else {}
        except json.JSONDecodeError:
            parsed_input = {}
        tool_calls.append(ToolCall(id=buf["id"], name=buf["name"], input=parsed_input))

    text_content = "".join(text_parts) or None

    usage = TokenUsage()
    if usage_chunk:
        usage = TokenUsage(
            input_tokens=usage_chunk.prompt_tokens or 0,
            output_tokens=usage_chunk.completion_tokens or 0,
        )

    # Reconstruct raw assistant message in the format the API expects for history
    reconstructed_tool_calls = None
    if tool_buffers:
        reconstructed_tool_calls = [
            {
                "id": tool_buffers[idx]["id"],
                "type": "function",
                "function": {
                    "name": tool_buffers[idx]["name"],
                    "arguments": "".join(tool_buffers[idx]["json"]),
                },
            }
            for idx in sorted(tool_buffers)
        ]

    return LLMResponse(
        text_content=text_content,
        tool_calls=tool_calls,
        raw_assistant_message={
            "role": "assistant",
            "content": text_content,
            "tool_calls": reconstructed_tool_calls,
        },
        usage=usage,
    )
