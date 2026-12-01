"""8:50 の予想の古さの門 freshness の _jst_day と _block_new_if_stale を直に確かめる（#2376）。

日の境（UTC 15:00）、プロセスの時計が JST のとき、読めない predicted_at、saved_day=None、
元のゲートの reason を残す枝を錨で留める。DB とブローカーは使わない。
"""

import unittest
from datetime import datetime, timedelta, timezone
from typing import cast
from unittest.mock import patch

import pandas as pd

from src.trading.execution.freshness import _block_new_if_stale, _jst_day
from src.trading.execution.stats import OrderExecutionStats
from src.trading.types import TradingGateStatus

_UTC_NOW = datetime(2026, 10, 29, 23, 50, tzinfo=timezone.utc)  # 8:50 JST（コンテナの時計）
_JST_TZ = timezone(timedelta(hours=9))
_JST_NOW = datetime(2026, 10, 30, 8, 50, tzinfo=_JST_TZ)  # 8:50 JST（ホストの時計）
_TODAY_JST = "20261030"

_OPEN_GATE = TradingGateStatus(
    is_allowed=True, stop_active=False, daily_loss=0.0, daily_loss_limit=20_000.0
)


def _stats() -> OrderExecutionStats:
    return cast(OrderExecutionStats, {})


def _reason(stats: OrderExecutionStats) -> str:
    return stats["stale_prediction_reason"] or ""


def _predictions(*predicted_at: str) -> pd.DataFrame:
    return pd.DataFrame(
        [{"symbol": f"{7200 + i}", "predicted_at": p} for i, p in enumerate(predicted_at)]
    )


class TestJstDay(unittest.TestCase):
    def test_utc_clock_before_boundary_is_same_jst_day(self) -> None:
        # UTC 14:59 は JST 23:59（同じ日）
        self.assertEqual(_jst_day("20261029_145900", _UTC_NOW), "20261029")

    def test_utc_clock_at_boundary_is_next_jst_day(self) -> None:
        # UTC 15:00 は JST の次の日の 0:00
        self.assertEqual(_jst_day("20261029_150000", _UTC_NOW), "20261030")

    def test_jst_clock_keeps_its_own_day(self) -> None:
        self.assertEqual(_jst_day("20261030_000000", _JST_NOW), "20261030")
        self.assertEqual(_jst_day("20261029_235959", _JST_NOW), "20261029")

    def test_trailing_text_after_15_chars_is_ignored(self) -> None:
        self.assertEqual(_jst_day("20261029_224343_extra", _UTC_NOW), "20261030")

    def test_unreadable_values_return_empty(self) -> None:
        for value in ("", "nan", "2026-10-30", float("nan"), None):
            with self.subTest(value=value):
                self.assertEqual(_jst_day(value, _UTC_NOW), "")


class TestBlockNewIfStale(unittest.TestCase):
    def _call(
        self,
        predictions: pd.DataFrame,
        saved_day: str | None,
        gate: TradingGateStatus = _OPEN_GATE,
        now: datetime = _UTC_NOW,
    ) -> tuple[TradingGateStatus, OrderExecutionStats]:
        stats = _stats()
        with patch("src.trading.execution.freshness._local_now", return_value=now):
            result = _block_new_if_stale(predictions, gate, saved_day, stats)
        return result, stats

    def test_saved_day_none_returns_gate_untouched(self) -> None:
        result, stats = self._call(_predictions("20261028_224343"), None)
        self.assertIs(result, _OPEN_GATE)
        self.assertNotIn("stale_prediction_reason", stats)

    def test_today_mark_and_today_run_pass(self) -> None:
        result, stats = self._call(_predictions("20261029_224343"), _TODAY_JST)
        self.assertIs(result, _OPEN_GATE)
        self.assertTrue(result.is_allowed)
        self.assertNotIn("stale_prediction_reason", stats)

    def test_today_on_jst_clock_passes(self) -> None:
        result, stats = self._call(_predictions("20261030_074343"), _TODAY_JST, now=_JST_NOW)
        self.assertTrue(result.is_allowed)
        self.assertNotIn("stale_prediction_reason", stats)

    def test_yesterday_run_blocks(self) -> None:
        result, stats = self._call(_predictions("20261028_224343"), _TODAY_JST)
        self.assertFalse(result.is_allowed)
        self.assertIn("20261028_224343", _reason(stats))
        self.assertEqual(result.reason, stats["stale_prediction_reason"])

    def test_missing_mark_blocks(self) -> None:
        result, stats = self._call(_predictions("20261029_224343"), "")
        self.assertFalse(result.is_allowed)
        self.assertIn("保存の終わりの印=なし", _reason(stats))

    def test_unreadable_predicted_at_blocks(self) -> None:
        for value in ("nan", "2026-10-30"):
            with self.subTest(value=value):
                result, stats = self._call(_predictions(value), _TODAY_JST)
                self.assertFalse(result.is_allowed)
                self.assertIn(_TODAY_JST, _reason(stats))

    def test_empty_predicted_at_blocks_with_unknown(self) -> None:
        result, stats = self._call(_predictions(""), _TODAY_JST)
        self.assertFalse(result.is_allowed)
        self.assertIn("最新の回=不明", _reason(stats))

    def test_original_reason_is_kept(self) -> None:
        gate = TradingGateStatus(
            is_allowed=True, stop_active=False, reason="元の理由", reason_code="X"
        )
        result, stats = self._call(_predictions("20261028_224343"), _TODAY_JST, gate=gate)
        self.assertFalse(result.is_allowed)
        self.assertEqual(result.reason, "元の理由")
        self.assertEqual(result.reason_code, "X")
        self.assertIn("stale_prediction_reason", stats)
        self.assertTrue(gate.is_allowed)  # 元のゲートは書き換えない


if __name__ == "__main__":
    unittest.main()
