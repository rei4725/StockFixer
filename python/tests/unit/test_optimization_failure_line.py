"""週の最適化の失敗の線を直に呼んで、欠けた行の数え方を固める（#3339）

raise_if_optimization_mostly_failed と _count_optimization_failed を、スケジューラ・状態ファイル・
Discord を通さずに呼ぶ。線の値は config.settings から読み、settings は変えない。
"""

import os
import sys
from fractions import Fraction
from typing import Any

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from config.settings import DAILY_FETCH_MAX_UNAVAILABLE_RATIO  # noqa: E402
from src.orchestration.job_errors import NonRetryableJobError  # noqa: E402
from src.orchestration.jobs.unavailable_gates import (  # noqa: E402
    _count_optimization_failed,
    raise_if_optimization_mostly_failed,
)


def _row(status: Any = "success", market: Any = "us", **extra: Any) -> dict[str, Any]:
    row: dict[str, Any] = {"symbol": "X", "market": market, "status": status}
    row.update(extra)
    return row


def _notify_failed(results: list[dict[str, Any]]) -> int:
    """weekly_optimization.py の完了の知らせと同じ数え方で失敗を数える。"""
    success = sum(1 for r in results if r.get("status") == "success")
    skipped = sum(1 for r in results if r.get("status") == "skipped")
    return len(results) - success - skipped


def _at_line() -> tuple[int, int]:
    """失敗の割合がちょうど線に等しくなる (失敗, 件数) を返す。"""
    frac = Fraction(DAILY_FETCH_MAX_UNAVAILABLE_RATIO).limit_denominator(1000)
    failed, total = frac.numerator, frac.denominator
    assert failed / total == DAILY_FETCH_MAX_UNAVAILABLE_RATIO
    return failed, total


def _rows(failed: int, total: int, market: Any = "us") -> list[dict[str, Any]]:
    return [_row("error", market) for _ in range(failed)] + [
        _row("success", market) for _ in range(total - failed)
    ]


_MIXED: list[dict[str, Any]] = [
    _row("success"),
    _row("skipped"),
    _row("error"),
    _row(None),
    _row("failed"),
    {"symbol": "NOSTATUS", "market": "jp"},
    _row(""),
    _row("SUCCESS"),
]


class TestCountOptimizationFailed:
    def test_success_and_skipped_are_not_counted(self) -> None:
        assert _count_optimization_failed([_row("success"), _row("skipped")]) == 0

    def test_missing_status_key_is_counted(self) -> None:
        assert _count_optimization_failed([{"symbol": "X", "market": "jp"}]) == 1

    def test_none_status_is_counted(self) -> None:
        assert _count_optimization_failed([_row(None)]) == 1

    @pytest.mark.parametrize("status", ["failed", "error", "", "SUCCESS", "Skipped"])
    def test_unknown_status_is_counted(self, status: str) -> None:
        assert _count_optimization_failed([_row(status)]) == 1

    def test_mixed_rows(self) -> None:
        # success・skipped の2行以外の6行が失敗
        assert _count_optimization_failed(_MIXED) == 6

    def test_empty_is_zero(self) -> None:
        assert _count_optimization_failed([]) == 0

    def test_matches_completion_notice_count(self) -> None:
        assert _count_optimization_failed(_MIXED) == _notify_failed(_MIXED)


class TestRaiseIfOptimizationMostlyFailed:
    def test_empty_raises(self) -> None:
        with pytest.raises(NonRetryableJobError) as exc:
            raise_if_optimization_mostly_failed([])
        assert str(exc.value) == "週次バックテスト最適化の結果が空だった"

    def test_exactly_at_line_does_not_raise(self) -> None:
        failed, total = _at_line()
        raise_if_optimization_mostly_failed(_rows(failed, total))

    def test_over_line_raises_with_overall_message(self) -> None:
        failed, total = _at_line()
        failed, total = failed + 1, total + 1
        assert failed / total > DAILY_FETCH_MAX_UNAVAILABLE_RATIO
        with pytest.raises(NonRetryableJobError) as exc:
            raise_if_optimization_mostly_failed(_rows(failed, total))
        assert str(exc.value) == (
            f"週次バックテスト最適化で失敗した銘柄が多すぎる: {failed} / 結果 {total}"
            f"（線 {DAILY_FETCH_MAX_UNAVAILABLE_RATIO:.0%}）"
        )

    def test_missing_status_rows_count_toward_overall_line(self) -> None:
        failed, total = _at_line()
        failed, total = failed + 1, total + 1
        rows = [{"symbol": "X", "market": "us"} for _ in range(failed)] + [
            _row("success") for _ in range(total - failed)
        ]
        with pytest.raises(NonRetryableJobError, match="失敗した銘柄が多すぎる"):
            raise_if_optimization_mostly_failed(rows)

    def test_all_skipped_does_not_raise(self) -> None:
        raise_if_optimization_mostly_failed([_row("skipped", "jp"), _row("skipped", "us")])


class TestOrderMarketLine:
    def test_jp_over_line_raises_with_jp_message(self) -> None:
        # jp は1件の失敗だけ。全体は us の成功で線の下に保つ
        us_success = [_row("success", "us") for _ in range(10)]
        results = [_row("error", "jp")] + us_success
        assert 1 / len(results) <= DAILY_FETCH_MAX_UNAVAILABLE_RATIO
        with pytest.raises(NonRetryableJobError) as exc:
            raise_if_optimization_mostly_failed(results)
        assert str(exc.value) == (
            "週次バックテスト最適化で jp の失敗した銘柄が多すぎる: 1 / jp の結果 1"
            f"（線 {DAILY_FETCH_MAX_UNAVAILABLE_RATIO:.0%}）"
        )

    def test_jp_exactly_at_line_does_not_raise(self) -> None:
        failed, total = _at_line()
        us_success = [_row("success", "us") for _ in range(total * 2)]
        raise_if_optimization_mostly_failed(_rows(failed, total, "jp") + us_success)

    def test_missing_market_rows_are_not_in_jp_denominator(self) -> None:
        # market の無い成功の行が jp の分母に入るなら jp は 1/11 で通るはず。入らないので 1/1 で投げる
        no_market_success = [{"symbol": "X", "status": "success"} for _ in range(10)]
        results = [_row("error", "jp")] + no_market_success
        with pytest.raises(
            NonRetryableJobError, match="jp の失敗した銘柄が多すぎる: 1 / jp の結果 1"
        ):
            raise_if_optimization_mostly_failed(results)

    def test_missing_market_failures_are_not_jp_failures(self) -> None:
        # market の無い失敗の行は jp の失敗に入らない。全体は線の下に保つ
        no_market_error = [{"symbol": "X", "status": "error"}]
        jp_success = [_row("success", "jp") for _ in range(10)]
        results = no_market_error + jp_success
        assert 1 / len(results) <= DAILY_FETCH_MAX_UNAVAILABLE_RATIO
        raise_if_optimization_mostly_failed(results)

    def test_no_jp_rows_skips_jp_line(self) -> None:
        failed, total = _at_line()
        # jp の行が0件。market の無い行と us の行だけで、全体は線ちょうど
        rows = [{"symbol": "X", "status": "error"} for _ in range(failed)] + [
            _row("success", "us") for _ in range(total - failed)
        ]
        raise_if_optimization_mostly_failed(rows)
