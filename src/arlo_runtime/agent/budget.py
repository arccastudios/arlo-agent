"""Budget warnings and tool result pruning — port of agent-loop.ts."""

from __future__ import annotations


def get_budget_warning(iteration: int, max_iterations: int) -> str | None:
    """Return a budget warning string when near the iteration limit."""
    remaining = max_iterations - iteration - 1
    if remaining <= 0:
        return (
            "BUDGET: This is your last iteration. You MUST respond with your "
            "final answer now — no more tool calls."
        )
    if remaining <= 3:
        return (
            f"BUDGET: Only {remaining} iteration(s) remaining. "
            "Wrap up and provide your final answer soon."
        )
    return None


def prune_tool_result(serialized: str, threshold: int = 6000) -> str:
    """Soft-trim a serialized tool result to prevent large payloads.

    Keeps first half + last half with a pruning marker. Pass 0 to disable.
    """
    if threshold <= 0 or len(serialized) <= threshold:
        return serialized
    half = threshold // 2
    pruned = len(serialized) - threshold
    return (
        serialized[:half]
        + f"\n…[{pruned} chars pruned]…\n"
        + serialized[-half:]
    )
