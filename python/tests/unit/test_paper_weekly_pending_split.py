"""紙の週の成績で、記録待ちの分割の段差を含む保有の週を欠けにすること（#3302）"""

import json
import os
import tempfile
import unittest
from datetime import date
from unittest.mock import patch

import pandas as pd

from src.trading.paper_equity import compute_weekly_results
from src.trading.paper_weekly_backfill import backfill_previous_weeks, write_week_file_unless_worse

_INITIAL = 1_000_000.0
_COLUMNS = ["market", "symbol", "side", "qty", "fill_price", "filled_at"]
# 対象の週は 2026-10-12〜10-16、基準の日は前週金曜 10-09
_AS_OF = date(2026, 10, 17)
_STEP_DAY = pd.Timestamp("2026-10-14")


def _raw_prices(end="2026-10-16"):
    """10-14 から生の終値が 1:2 の分割の比で半分になる（記録待ちの間の生の終値）。"""
    idx = pd.bdate_range("2026-09-28", end)
    prices = pd.Series(100.0, index=idx)
    prices[prices.index >= _STEP_DAY] = 50.0
    return prices


def _raw_loader(market, symbol):
    return _raw_prices()


def _adjusted_loader(market, symbol):
    """分割の記録が届き、過去の足も調整し直された終値（段差なし）。"""
    return pd.Series(50.0, index=pd.bdate_range("2026-09-28", "2026-10-23"))


def _no_split(market, symbol):
    return None


def _recorded_split(market, symbol):
    return pd.Series({_STEP_DAY: 2.0})


def _benchmark_fetcher(ticker, start, end):
    returns = {"1306.T": 0.02, "^GSPC": -0.01}
    return {"ticker": ticker, "total_return": returns[ticker], "start": start, "end": end}


class TestWeeklyPendingSplitStep(unittest.TestCase):
    def setUp(self):
        self.orders = pd.DataFrame(
            [("jp", "7203", 1, 1000, 100.0, pd.Timestamp("2026-10-07"))],
            columns=_COLUMNS,
        )

    def _compute(self, price_loader, split_loader, as_of=_AS_OF):
        return compute_weekly_results(
            self.orders,
            price_loader,
            _INITIAL,
            as_of,
            _benchmark_fetcher,
            split_loader=split_loader,
        )

    def test_pending_split_step_marks_market_as_defect(self):
        """週の中に比 0.5 の段差があり分割の記録が空なら、偽の騰落を書かず欠けにする"""
        with patch("src.trading.paper_equity.logger") as logger:
            result = self._compute(_raw_loader, _no_split)

        jp = result["markets"]["jp"]
        self.assertIsNone(jp["weekly_return"])
        self.assertIsNone(jp["excess_return"])
        self.assertIsNone(jp["exposure"])
        self.assertIsNone(jp["max_exposure"])
        self.assertIsNone(jp["max_drawdown"])
        self.assertEqual(jp["pending_split_step"], ["7203"])
        self.assertEqual(jp["split_fetch_failed"], [])
        self.assertTrue(
            any("記録待ちの分割" in str(c.args[0]) for c in logger.warning.call_args_list)
        )
        # 保有の無い市場は欠けにしない
        us = result["markets"]["us"]
        self.assertEqual(us["pending_split_step"], [])
        self.assertEqual(us["excess_return"], 0.0)

    def test_adjusted_prices_with_split_record_keep_weekly_values(self):
        """分割の記録があり生の終値が調整し直された保有は、今までどおり評価する"""
        jp = self._compute(_adjusted_loader, _recorded_split)["markets"]["jp"]

        self.assertEqual(jp["pending_split_step"], [])
        self.assertAlmostEqual(jp["weekly_return"], 0.0)
        self.assertAlmostEqual(jp["exposure"], 0.1)
        self.assertAlmostEqual(jp["excess_return"], -0.1 * 0.02)

    def test_step_past_pending_days_is_real_move(self):
        """最新の足が段差の日から5営業日を過ぎても記録が無ければ、本当の値動きとして評価する"""
        jp = self._compute(lambda m, s: _raw_prices("2026-10-30"), _no_split)["markets"]["jp"]

        self.assertEqual(jp["pending_split_step"], [])
        self.assertAlmostEqual(jp["weekly_return"], -0.05)
        # 10-09・12・13 は 0.1、10-14・15 は 5万 ÷ 95万
        self.assertAlmostEqual(jp["exposure"], (0.3 + 2 * 50_000 / 950_000) / 5, places=6)
        self.assertAlmostEqual(jp["excess_return"], -0.05 - jp["exposure"] * 0.02, places=6)

    def test_step_before_holding_is_ignored(self):
        """保有の初日の前の足より前の段差は、週を欠けにしない"""
        self.orders = pd.DataFrame(
            [("jp", "7203", 1, 1000, 50.0, pd.Timestamp("2026-10-15"))],
            columns=_COLUMNS,
        )

        jp = self._compute(_raw_loader, _no_split)["markets"]["jp"]

        self.assertEqual(jp["pending_split_step"], [])
        self.assertAlmostEqual(jp["weekly_return"], 0.0)

    def test_backfill_recomputes_week_after_record_arrives(self):
        """欠けで書いた週は、記録が届いた後の回の見直しで計算し直される"""
        with tempfile.TemporaryDirectory() as tmp:
            first = self._compute(_raw_loader, _no_split)
            write_week_file_unless_worse(tmp, first)

            backfill_previous_weeks(
                date(2026, 10, 23),
                lambda day: self._compute(_adjusted_loader, _recorded_split, day),
                tmp,
            )

            path = os.path.join(tmp, f"{first['week']}.json")
            with open(path, encoding="utf-8") as f:
                written = json.load(f)
            jp = written["markets"]["jp"]
            self.assertEqual(jp["pending_split_step"], [])
            self.assertAlmostEqual(jp["weekly_return"], 0.0)
            self.assertIsNotNone(jp["excess_return"])

    def test_remaining_reason_names_pending_split_symbols(self):
        """記録が届かず欠けが残る週の理由の文に、その市場の記録待ちの分割の銘柄を添える（#3317）"""
        with tempfile.TemporaryDirectory() as tmp:
            first = self._compute(_raw_loader, _no_split)
            write_week_file_unless_worse(tmp, first)
            sent = []

            def notify(text):
                sent.append(text)
                return True

            backfill_previous_weeks(
                date(2026, 10, 23),
                lambda day: self._compute(_raw_loader, _no_split, day),
                tmp,
                notify=notify,
            )

        self.assertEqual(len(sent), 1)
        self.assertIn(f"{first['week']}: jp 超過の騰落率が null（記録待ちの分割: 7203）", sent[0])
        self.assertNotIn("us 超過", sent[0])


if __name__ == "__main__":
    unittest.main()
