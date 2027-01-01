"""ユニットテスト: レジームレバレッジ戦略の3つの決済で決済の手数料を引く(#3940)。

建てる回と同じ率 0.33%・上限 16.5 ドルで、決済の値段のドル×株数から手数料を求め、
決済に使ったドル円で円にして equity_now_jpy から引く。期待値は手で計算した数を書く。
"""

import unittest
from datetime import datetime

from src.trading.regime_leverage_strategy.service import (
    decide_daily_check,
    decide_weekly_exit,
)
from src.trading.regime_leverage_strategy.types import RegimeLeverageSnapshot


def _snapshot(**overrides) -> RegimeLeverageSnapshot:
    base = dict(
        id=1,
        executed_at=datetime(2026, 1, 2),
        action="entry",
        reason="regime_entry",
        spy_price_usd=500.0,
        usdjpy_rate=145.0,
        shares=27.0,
        entry_date=datetime(2026, 1, 2),
        entry_price_jpy=72500.0,
        entry_commission_jpy=0.0,
        equity_at_entry_jpy=1_000_000.0,
        stop_price_jpy=65000.0,
        equity_now_jpy=1_000_000.0,
        maintenance_ratio=None,
    )
    base.update(overrides)
    return RegimeLeverageSnapshot(**base)


class TestRegimeFlipExitCommission(unittest.TestCase):
    def test_capped_commission(self):
        # 決済の値段 470*0.999 = 469.53 ドル、×27株 = 12,677.31 ドル、×0.33% = 41.83 → 上限 16.5
        # 直す前: 1,000,000 + (68,551.38-72,500)*27 - 72,500*27*0.03/365*14 = 891,134.7942
        # 手数料 16.5*146 = 2,409.0 → 888,725.7942
        decision = decide_weekly_exit(
            _snapshot(),
            week_close_usd=470.0,
            ma200_usd=480.0,
            usdjpy_rate=146.0,
            now=datetime(2026, 1, 16),
        )
        self.assertEqual(decision.reason, "regime_flip")
        self.assertAlmostEqual(decision.equity_now_jpy, 888725.7942, places=3)

    def test_uncapped_commission(self):
        # 469.53*5 = 2,347.65 ドル、×0.33% = 7.747245 ドル(上限に当たらない)、×146 = 1,131.0978
        # 直す前: 1,000,000 + (68,551.38-72,500)*5 - 72,500*5*0.03/365*14 = 979,839.7767
        decision = decide_weekly_exit(
            _snapshot(shares=5.0),
            week_close_usd=470.0,
            ma200_usd=480.0,
            usdjpy_rate=146.0,
            now=datetime(2026, 1, 16),
        )
        self.assertEqual(decision.reason, "regime_flip")
        self.assertAlmostEqual(decision.equity_now_jpy, 978708.6789, places=3)


class TestMarginCallExitCommission(unittest.TestCase):
    def test_capped_commission(self):
        # 決済の値段 200*0.999 = 199.8 ドル、×4,000株 → 上限 16.5、×145 = 2,392.5
        # 直す前: 1,000,000 + (28,971-72,500)*4,000 - 72,500*4,000*0.03/365*3 = -173,187,506.8493
        snap = _snapshot(shares=4000.0, stop_price_jpy=1000.0)
        decision = decide_daily_check(
            snap, day_low_usd=200.0, usdjpy_rate=145.0, now=datetime(2026, 1, 5)
        )
        self.assertEqual(decision.reason, "margin_call")
        self.assertAlmostEqual(decision.equity_now_jpy, -173189899.3493, places=3)

    def test_uncapped_commission(self):
        # 決済の値段 400*0.999 = 399.6 ドル、×1株 ×0.33% = 1.31868 ドル、×145 = 191.2086
        # 直す前: 10,000 + (57,942-72,500)*1 - 72,500*0.03/365*3 = -4,575.8767
        snap = _snapshot(shares=1.0, equity_at_entry_jpy=10_000.0, stop_price_jpy=1000.0)
        decision = decide_daily_check(
            snap, day_low_usd=400.0, usdjpy_rate=145.0, now=datetime(2026, 1, 5)
        )
        self.assertEqual(decision.reason, "margin_call")
        self.assertAlmostEqual(decision.equity_now_jpy, -4767.0853, places=3)


class TestInitialStopExitCommission(unittest.TestCase):
    def test_capped_commission(self):
        # 線の値段 70,000*0.999 = 69,930 円、/145 = 482.2759 ドル、×27株 ×0.33% = 42.97 → 上限、
        # ×145 = 2,392.5。直す前: 1,000,000 + (69,930-72,500)*27 - 482.6712 = 930,127.3288
        snap = _snapshot(stop_price_jpy=70000.0)
        decision = decide_daily_check(
            snap, day_low_usd=470.0, usdjpy_rate=145.0, now=datetime(2026, 1, 5)
        )
        self.assertEqual(decision.reason, "initial_stop")
        self.assertAlmostEqual(decision.equity_now_jpy, 927734.8288, places=3)

    def test_uncapped_commission(self):
        # 69,930 円×5株 = 349,650 円(2,411.3793 ドル)、×0.33% = 7.9576 ドル、×145 = 1,153.845
        # 直す前: 1,000,000 + (69,930-72,500)*5 - 72,500*5*0.03/365*3 = 987,060.6164
        snap = _snapshot(shares=5.0, stop_price_jpy=70000.0)
        decision = decide_daily_check(
            snap, day_low_usd=470.0, usdjpy_rate=145.0, now=datetime(2026, 1, 5)
        )
        self.assertEqual(decision.reason, "initial_stop")
        self.assertAlmostEqual(decision.equity_now_jpy, 985906.7714, places=3)


if __name__ == "__main__":
    unittest.main()
