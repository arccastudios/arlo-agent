"""Tests for agent loop budget and pruning utilities."""

from arlo_runtime.agent.budget import get_budget_warning, prune_tool_result


class TestBudgetWarning:
    def test_no_warning_early(self):
        assert get_budget_warning(0, 25) is None
        assert get_budget_warning(10, 25) is None
        assert get_budget_warning(20, 25) is None

    def test_warning_near_end(self):
        w = get_budget_warning(22, 25)
        assert w is not None
        assert "2 iteration(s) remaining" in w

    def test_last_iteration_warning(self):
        w = get_budget_warning(24, 25)
        assert w is not None
        assert "last iteration" in w

    def test_warning_with_3_remaining(self):
        w = get_budget_warning(21, 25)
        assert w is not None
        assert "3 iteration(s) remaining" in w


class TestPruneToolResult:
    def test_no_prune_short_text(self):
        text = '{"result": "ok"}'
        assert prune_tool_result(text, 6000) == text

    def test_prune_long_text(self):
        text = "x" * 10000
        pruned = prune_tool_result(text, 6000)
        assert len(pruned) < len(text)
        assert "chars pruned" in pruned

    def test_disabled_with_zero(self):
        text = "x" * 10000
        assert prune_tool_result(text, 0) == text

    def test_preserves_ends(self):
        text = "START" + "x" * 10000 + "END"
        pruned = prune_tool_result(text, 6000)
        assert pruned.startswith("START")
        assert pruned.endswith("END")
