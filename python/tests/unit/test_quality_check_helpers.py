"""quality_check の部品 price_step_issue と _max_consecutive_true を直に確かめる（#3742）。"""

from typing import List, Tuple

import pandas as pd

from src.market_data.quality_check import _max_consecutive_true, price_step_issue


def _steps(n: int) -> List[Tuple[str, float]]:
    return [(f"2026-10-{i + 1:02d}", 1.5 + i * 0.1) for i in range(n)]


class TestPriceStepIssue:
    def test_one_step_is_price_step_warning(self) -> None:
        issue = price_step_issue([("2026-10-29", 1.8)])
        assert issue.check == "price_step"
        assert issue.level == "warning"
        assert "1本" in issue.detail
        assert "2026-10-29 1.800倍" in issue.detail

    def test_ratio_shown_with_three_decimals(self) -> None:
        issue = price_step_issue([("2026-10-29", 0.33333)])
        assert "2026-10-29 0.333倍" in issue.detail

    def test_exactly_five_steps_all_shown(self) -> None:
        steps = _steps(5)
        issue = price_step_issue(steps)
        assert "5本" in issue.detail
        for day, ratio in steps:
            assert f"{day} {ratio:.3f}倍" in issue.detail
        assert "、".join(f"{d} {r:.3f}倍" for d, r in steps) in issue.detail

    def test_seven_steps_shows_total_but_only_first_five(self) -> None:
        steps = _steps(7)
        issue = price_step_issue(steps)
        assert issue.check == "price_step"
        assert issue.level == "warning"
        assert "7本" in issue.detail
        for day, ratio in steps[:5]:
            assert f"{day} {ratio:.3f}倍" in issue.detail
        assert "2026-10-06" not in issue.detail
        assert "2026-10-07" not in issue.detail


class TestMaxConsecutiveTrue:
    def test_empty_series_is_zero(self) -> None:
        assert _max_consecutive_true(pd.Series([], dtype=bool)) == 0

    def test_all_false_is_zero(self) -> None:
        assert _max_consecutive_true(pd.Series([False] * 4)) == 0

    def test_all_true_is_length(self) -> None:
        assert _max_consecutive_true(pd.Series([True] * 6)) == 6

    def test_run_until_end_is_counted(self) -> None:
        assert _max_consecutive_true(pd.Series([False, True, False, True, True, True])) == 3

    def test_two_runs_takes_longer(self) -> None:
        series = pd.Series([True, True, False, True, True, True, False])
        assert _max_consecutive_true(series) == 3

    def test_longer_run_first_is_kept(self) -> None:
        series = pd.Series([True, True, True, False, True, True])
        assert _max_consecutive_true(series) == 3

    def test_false_resets_count(self) -> None:
        series = pd.Series([True, False, True, False, True])
        assert _max_consecutive_true(series) == 1
