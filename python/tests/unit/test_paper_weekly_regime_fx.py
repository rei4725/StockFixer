"""核の regime で書く us の週は、比べる指数をドル円で円に直す（#3710）。"""

from datetime import date, datetime
from types import SimpleNamespace

import pandas as pd
import pytest

from src.trading.brokers.base import OrderSide
from src.trading.paper_equity import compute_weekly_results
from src.trading.paper_weekly_regime import build_regime_core_series

# W43（10-19〜10-23）の前週の終わり 10-16 と週の終わり 10-23
_DAYS = pd.bdate_range("2026-10-12", "2026-10-23")


def _row(row_id, day, shares, spy, fx, equity):
    return SimpleNamespace(
        id=row_id,
        executed_at=day.to_pydatetime().replace(hour=22, minute=30),
        action="noop",
        reason="daily_noop",
        shares=shares,
        spy_price_usd=spy,
        usdjpy_rate=fx,
        equity_now_jpy=equity,
    )


def _held_rows(fx_by_day):
    """SPY を1倍で持ち（現金 0）、SPY のドルの値は 700 のまま、ドル円だけが動く。"""
    rows = []
    for i, day in enumerate(_DAYS, start=1):
        fx = fx_by_day(day)
        rows.append(_row(i, day, 10, 700.0, fx, 10 * 700.0 * fx))
    return rows


def _rising_fx(day):
    # 前週の終わりまでは 150、W43 は毎日上がり 10-23 に 153
    if day <= pd.Timestamp("2026-10-16"):
        return 150.0
    return 150.0 + 0.6 * (day - pd.Timestamp("2026-10-16")).days / 7 * 5


def _flat_fetcher(ticker, start, end):
    return {"total_return": 0.0, "start": start}


def _flat_closes(ticker, start, end):
    days = pd.bdate_range("2026-09-01", "2026-12-31")
    return pd.Series([5000.0] * len(days), index=days)


def _us(rows):
    result = compute_weekly_results(
        pd.DataFrame(),
        lambda m, s: None,
        1_000_000.0,
        date(2026, 10, 24),
        _flat_fetcher,
        benchmark_close_loader=_flat_closes,
        regime_core=build_regime_core_series(rows),
    )
    return result["markets"]["us"]


def test_fx_only_week_has_near_zero_excess():
    """SPY のドルの値が動かずドル円だけが動いた核の週は、超過が 0 に近い"""
    us = _us(_held_rows(_rising_fx))
    assert us["weekly_return"] == pytest.approx(153.0 / 150.0 - 1, abs=1e-6)
    assert us["exposure"] == pytest.approx(1.0)
    assert us["benchmark_return"] == pytest.approx(153.0 / 150.0 - 1, abs=1e-9)
    assert us["excess_return"] == pytest.approx(0.0, abs=1e-6)
    assert us["benchmark_currency"] == "JPY"


def test_fx_drop_enters_benchmark_drawdown():
    """円高で円の評価額が落ちた分は、比べる指数の落ち込みにも同じく入る"""
    us = _us(_held_rows(lambda day: 150.0 if day <= pd.Timestamp("2026-10-16") else 140.0))
    assert us["max_drawdown"] == pytest.approx(1 - 140.0 / 150.0, abs=1e-6)
    assert us["benchmark_max_drawdown"] == pytest.approx(us["max_drawdown"], abs=1e-6)


def test_cash_only_core_week_keeps_zero_excess():
    """核が現金だけの週は、ドル円が動いても超過は 0 のまま"""
    rows = [_row(i, day, 0, 700.0, _rising_fx(day), 1e6) for i, day in enumerate(_DAYS, 1)]
    us = _us(rows)
    assert us["weekly_return"] == 0
    assert us["exposure"] == 0
    assert us["excess_return"] == 0
    assert us["benchmark_currency"] == "JPY"


def test_week_without_fx_on_the_day_keeps_dollar_benchmark():
    """週の終わりの行にドル円が無い週は、今のドルの比べ方のまま残し印を USD にする"""
    rows = _held_rows(_rising_fx)
    rows[-1] = _row(len(rows), _DAYS[-1], 10, 700.0, None, 10 * 700.0 * 153.0)
    us = _us(rows)
    assert us["benchmark_return"] == 0.0
    assert us["benchmark_currency"] == "USD"


def test_filled_us_week_compares_in_dollars():
    """紙の約定で書く us の週は今のドルの比べ方のまま、印は USD"""
    orders = pd.DataFrame(
        [("us", "AAPL", int(OrderSide.BUY), 10, 100.0, datetime(2026, 10, 14))],
        columns=["market", "symbol", "side", "qty", "fill_price", "filled_at"],
    )
    closes = pd.Series(110.0, index=pd.bdate_range("2026-10-01", "2026-10-31"))
    result = compute_weekly_results(
        orders,
        lambda m, s: closes,
        1_000_000.0,
        date(2026, 10, 24),
        lambda t, s, e: {"total_return": 0.01, "start": s},
        regime_core=build_regime_core_series(_held_rows(_rising_fx)),
    )
    us = result["markets"]["us"]
    assert us["benchmark_return"] == 0.01
    assert us["benchmark_currency"] == "USD"
    assert "benchmark_currency" not in result["markets"]["jp"]
