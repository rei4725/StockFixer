"""simulate_regime_leverage_with_stop の片道の売買の費用（#3187）。

simulate_regime_leverage（#3165）と同じ式で、持つ量が変わった日に、変わった量の絶対値×率を
その日の騰落から引く。週の判定で入る・出るときは次の営業日、損切りで出るときはその日に引く。
日付は 2024-01-01（月曜）からの営業日で、index[4]・[9]・[14]・[19]・[24] が金曜になる。
"""

import math

import numpy as np
import pandas as pd
import pytest

from src.backtest.index_strategies import TRADING_DAYS_PER_YEAR, week_end_flags
from src.backtest.index_strategies_stop import simulate_regime_leverage_with_stop, wilder_atr

_ATR_AT_ENTRY = 37 / 14
_STOP = 110 - _ATR_AT_ENTRY


def _frame(close: list[float]) -> pd.DataFrame:
    values = np.array(close, dtype=float)
    index = pd.bdate_range("2024-01-01", periods=len(values))
    return pd.DataFrame(
        {"Open": values, "High": values + 1, "Low": values - 1, "Close": values}, index=index
    )


def _wavy_ohlc(days: int = 400) -> pd.DataFrame:
    index = pd.bdate_range("2020-01-01", periods=days)
    rng = np.random.default_rng(7)
    trend = 0.3 * np.sin(np.linspace(0, 14, days))
    close = 100 * np.exp(trend + rng.normal(0, 0.012, days).cumsum())
    return pd.DataFrame(
        {"Open": close * 0.999, "High": close * 1.01, "Low": close * 0.985, "Close": close},
        index=index,
    )


def _old_curve(ohlc, leverage, atr_mult, annual_interest, ma_window):
    """費用を足す前の simulate_regime_leverage_with_stop と同じ式。"""
    close = ohlc["Close"].to_numpy(dtype=float)
    low = ohlc["Low"].to_numpy(dtype=float)
    day_open = ohlc["Open"].to_numpy(dtype=float)
    ma = ohlc["Close"].rolling(ma_window, min_periods=ma_window).mean().to_numpy()
    atr = wilder_atr(ohlc).to_numpy()
    is_week_end = week_end_flags(ohlc.index).to_numpy()
    borrow_cost = max(leverage - 1.0, 0.0) * annual_interest / TRADING_DAYS_PER_YEAR
    holding, stop, equity, values = False, math.nan, 1.0, []
    for i in range(len(close)):
        if i > 0 and holding:
            if low[i] <= stop:
                fill = (
                    stop if math.isnan(day_open[i]) or day_open[i] <= 0 else min(stop, day_open[i])
                )
                day_return = fill / close[i - 1] - 1
                holding = False
            else:
                day_return = close[i] / close[i - 1] - 1
            equity = max(equity * (1 + leverage * day_return - borrow_cost), 0.0)
        values.append(equity)
        if is_week_end[i]:
            up = not math.isnan(ma[i]) and close[i] > ma[i]
            if holding and not up:
                holding = False
            elif not holding and up and not math.isnan(atr[i]):
                holding = True
                stop = close[i] - atr_mult * atr[i]
    return pd.Series(values, index=ohlc.index, dtype=float)


@pytest.mark.parametrize("leverage", [1.0, 2.0])
@pytest.mark.parametrize("atr_mult", [1.0, 2.5])
def test_zero_cost_matches_the_old_curve(leverage, atr_mult):
    ohlc = _wavy_ohlc()
    new = simulate_regime_leverage_with_stop(
        ohlc, leverage, atr_mult, 0.03, ma_window=20, one_way_cost=0.0
    )
    old = _old_curve(ohlc, leverage, atr_mult, 0.03, 20)
    # 損切りで出る回と週の判定で出る回の両方を通っていること
    assert (new.diff().fillna(0.0) != 0).any()
    pd.testing.assert_series_equal(new, old, check_names=False, check_exact=True)


def test_stop_exit_and_reentry_charge_amount_times_rate():
    # 金曜 index[19] に110で入り、月曜 index[20] から持つ（入る費用は月曜に引く）。
    # 金曜 index[24] は寄り112・安値100で線を割って出て（その日に引く）、終値115で入り直し、
    # 月曜 index[25] から持つ（入り直しの費用は月曜に引く）
    ohlc = _frame([100.0] * 19 + [110.0] + [111.0, 112.0, 113.0, 114.0, 115.0, 116.0, 117.0])
    ohlc.loc[ohlc.index[24], ["Open", "High", "Low"]] = [112.0, 116.0, 100.0]
    ohlc.loc[ohlc.index[25], "Low"] = 115.0
    ohlc.loc[ohlc.index[26], "Low"] = 116.0
    leverage, rate = 2.0, 0.01
    charge = leverage * rate  # 変わった量2.0×率0.01

    free = simulate_regime_leverage_with_stop(ohlc, leverage, atr_mult=1.0, ma_window=2)
    paid = simulate_regime_leverage_with_stop(
        ohlc, leverage, atr_mult=1.0, ma_window=2, one_way_cost=rate
    )

    # 手で追った値: 入る月曜・損切りの金曜・入り直しの月曜に、それぞれ 0.02 を引く
    expected = [1 + leverage * (111 / 110 - 1) - charge]
    for prev, cur in [(111, 112), (112, 113), (113, 114)]:
        expected.append(expected[-1] * (1 + leverage * (cur / prev - 1)))
    expected.append(expected[-1] * (1 + leverage * (_STOP / 114 - 1) - charge))
    expected.append(expected[-1] * (1 + leverage * (116 / 115 - 1) - charge))
    expected.append(expected[-1] * (1 + leverage * (117 / 116 - 1)))
    assert paid.iloc[:20].tolist() == [1.0] * 20
    assert paid.iloc[20:].tolist() == pytest.approx(expected)

    free_daily = free / free.shift(1, fill_value=1.0) - 1
    paid_daily = paid / paid.shift(1, fill_value=1.0) - 1
    gap = (free_daily - paid_daily).round(12)
    expected_gap = pd.Series(0.0, index=ohlc.index)
    expected_gap.iloc[[20, 24, 25]] = charge
    pd.testing.assert_series_equal(gap, expected_gap, check_names=False, atol=1e-12, rtol=0)


def test_week_end_exit_charges_on_next_day():
    # 金曜 index[24] の終値113は2日の線より下で、月曜 index[25] から現金。出る費用は月曜に引く
    ohlc = _frame([100.0] * 19 + [110.0] + [111.0, 112.0, 113.0, 114.0, 113.0, 130.0, 90.0])
    rate = 0.005

    paid = simulate_regime_leverage_with_stop(
        ohlc, 1.0, atr_mult=1.0, ma_window=2, one_way_cost=rate
    )

    friday = (1 + (111 / 110 - 1) - rate) * (113 / 111)
    assert math.isclose(paid.iloc[24], friday)
    assert math.isclose(paid.iloc[25], friday * (1 - rate))
    assert math.isclose(paid.iloc[26], friday * (1 - rate))
