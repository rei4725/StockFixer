"""us の核と約定の分かれ目を、対象の週の終わりまでの us の約定で決めるテスト（#3703）。"""

from datetime import date, datetime

import pandas as pd
from tests.unit.test_paper_weekly_regime_core import _closes, _fetcher, _rows

from src.trading.brokers.base import OrderSide
from src.trading.paper_equity import compute_weekly_results
from src.trading.paper_weekly_regime import (
    CORE_SOURCE,
    CORE_SOURCE_KEY,
    build_regime_core_series,
)

# 2026-10-24（土）の as_of は 10-19〜10-23 の週（W43）を対象にする
AS_OF = date(2026, 10, 24)


def _orders(filled_at):
    return pd.DataFrame(
        [
            {
                "market": "us",
                "symbol": "AAPL",
                "side": int(OrderSide.BUY),
                "qty": 10,
                "fill_price": 200.0,
                "filled_at": filled_at,
            }
        ]
    )


def _prices(market, symbol):
    days = pd.bdate_range("2026-09-01", "2026-12-31")
    return pd.Series([200.0 + i for i in range(len(days))], index=days)


def _us(orders):
    result = compute_weekly_results(
        orders,
        _prices,
        1_000_000.0,
        AS_OF,
        _fetcher,
        split_loader=lambda m, s: None,
        benchmark_close_loader=_closes,
        regime_core=build_regime_core_series(_rows()),
    )
    return result["markets"]["us"]


def test_fill_only_after_week_keeps_core_row():
    """対象の週より後にだけ us の約定があれば、us は核の値で印は regime_leverage_log"""
    us = _us(_orders(datetime(2026, 10, 28, 14, 0)))
    assert us[CORE_SOURCE_KEY] == CORE_SOURCE
    assert us["exposure"] > 0
    # 核の 10-16 の評価額 1,005,000 から 10-23 の 1,010,000
    assert abs(us["weekly_return"] - (1_010_000 / 1_005_000 - 1)) < 1e-5


def test_fill_in_week_uses_fill_valuation():
    """週の中に us の約定があれば、今のとおり約定の評価額で印は null"""
    us = _us(_orders(datetime(2026, 10, 21, 14, 0)))
    assert us[CORE_SOURCE_KEY] is None
    assert us["fills"] == 1
    assert us["exposure"] > 0


def test_fill_on_week_end_day_uses_fill_valuation():
    """週の終わりの金曜の約定は週の中として数え、約定の評価額で印は null"""
    us = _us(_orders("2026-10-23 15:30:00"))
    assert us[CORE_SOURCE_KEY] is None
    assert us["fills"] == 1


def test_fill_before_week_uses_fill_valuation():
    """週より前に us の約定があれば、約定の評価額で印は null"""
    us = _us(_orders(datetime(2026, 10, 7, 14, 0)))
    assert us[CORE_SOURCE_KEY] is None
    assert us["fills"] == 0
    assert us["exposure"] > 0
