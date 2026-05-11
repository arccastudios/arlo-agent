"""Policy hooks — port of vps-runtime/src/harness-policy.ts."""

from __future__ import annotations

from typing import Any, Protocol

from ..types import HarnessStep, RuntimeExecutionJobPayload


class PolicyHooks(Protocol):
    async def before_tool(
        self,
        payload: RuntimeExecutionJobPayload,
        step: HarnessStep,
    ) -> None: ...

    async def after_tool(
        self,
        payload: RuntimeExecutionJobPayload,
        step: HarnessStep,
        result: dict[str, Any],
    ) -> None: ...


class DefaultPolicyHooks:
    """Default implementation — delegates to tool.policy if defined."""

    def __init__(self, get_tool: Any) -> None:
        self._get_tool = get_tool

    async def before_tool(
        self,
        payload: RuntimeExecutionJobPayload,
        step: HarnessStep,
    ) -> None:
        tool = self._get_tool(step.tool_id)
        if tool.policy is not None:
            tool.policy(step.input, payload.constraints)

    async def after_tool(
        self,
        payload: RuntimeExecutionJobPayload,
        step: HarnessStep,
        result: dict[str, Any],
    ) -> None:
        pass
