"""Tool registry — port of vps-runtime/src/harness-tools.ts.

Tools with missing env vars or
failed `available()` checks are silently omitted from the schema sent to
the LLM instead of failing at runtime.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from ..agent.providers import is_openai_compat
from ..config import RuntimeConfig
from ..types import JobConstraints


@dataclass
class ToolContext:
    config: RuntimeConfig
    timeout_ms: int
    run_id: str | None = None
    conversation_id: str | None = None
    user_id: str | None = None
    # Active workspace id, if any. When present, memory.save auto-tags
    # facts with it and memory.search boosts matching results. NULL means
    # the caller is outside any workspace context (tests, legacy payloads).
    workspace_id: str | None = None
    credential_env: dict[str, str] = field(default_factory=dict)  # env_var -> value
    credential_map: dict[str, dict[str, Any]] = field(default_factory=dict)  # service -> {env_var, is_platform}
    input_requests: list[dict[str, Any]] = field(default_factory=list)
    # Per-turn counter incremented on each memory(save). Observed at task
    # end as a histogram (memory_saves_per_turn) to watch for omnibus /
    # consolidation behaviour. See MEMORY_CONTRADICTION_DETECTION.md.
    memory_saves_this_turn: int = 0


class HarnessToolError(Exception):
    """Structured tool error with a machine-readable code."""

    def __init__(
        self,
        code: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.details = details


@dataclass
class HarnessTool:
    id: str
    description: str
    parameters: dict[str, Any]
    run: Callable[[dict[str, Any], ToolContext], Awaitable[dict[str, Any]]]
    policy: Callable[[dict[str, Any], JobConstraints], None] | None = None
    available: Callable[[], bool] | None = None
    requires_env: list[str] | None = None


class ToolRegistry:
    """Central registry for all harness tools."""

    def __init__(self, tools: list[HarnessTool] | None = None) -> None:
        self._tools: dict[str, HarnessTool] = {}
        for tool in tools or []:
            self._tools[tool.id] = tool

    def register(self, tool: HarnessTool) -> None:
        self._tools[tool.id] = tool

    def get(self, tool_id: str) -> HarnessTool:
        tool = self._tools.get(tool_id)
        if tool is None:
            raise HarnessToolError("UNKNOWN_TOOL", f"Tool {tool_id} is not registered.")
        return tool

    def list(self) -> list[HarnessTool]:
        return list(self._tools.values())

    def available_tools(self) -> list[HarnessTool]:
        """Return only tools that pass their availability check."""
        result: list[HarnessTool] = []
        for tool in self._tools.values():
            # Check required env vars
            if tool.requires_env:
                if not all(os.environ.get(k, "").strip() for k in tool.requires_env):
                    continue

            # Check custom availability
            if tool.available is not None:
                try:
                    if not tool.available():
                        continue
                except Exception:
                    continue

            result.append(tool)
        return result

    def to_tool_definitions(
        self,
        provider: str,
        *,
        only_available: bool = True,
    ) -> list[dict[str, Any]]:
        """Export tool schemas for LLM consumption."""
        tools = self.available_tools() if only_available else self.list()
        definitions: list[dict[str, Any]] = []

        for tool in tools:
            # Both APIs require names matching ^[a-zA-Z0-9_-]+$; replace dots.
            safe_name = tool.id.replace(".", "_")
            if is_openai_compat(provider):
                definitions.append(
                    {
                        "type": "function",
                        "function": {
                            "name": safe_name,
                            "description": tool.description,
                            "parameters": tool.parameters,
                        },
                    }
                )
            else:
                definitions.append(
                    {
                        "name": safe_name,
                        "description": tool.description,
                        "input_schema": tool.parameters,
                    }
                )

        return definitions

    def build_sanitized_map(self) -> dict[str, HarnessTool]:
        """Build reverse map: sanitized_name -> tool (for Anthropic)."""
        return {
            tool.id.replace(".", "_"): tool
            for tool in self._tools.values()
        }
