"""simulate_regime_leverage_with_stop の損切りの約定・資産0の止め・週末の入り直し・ATR の枝（#3036）。

期待の値は index_strategies_stop.py の式を手で追って書く。日付は 2024-01-01（月曜）からの営業日で、
index[4]・[9]・[14]・[19]・[24] が金曜（週の最後の営業日）になる。
"""

import math

import numpy as np
import pandas as pd
import pytest

from src.backtest.index_strategies_stop import simulate_regime_leverage_with_stop

# 100 が19日続いた後の金曜 index[19] に終値110で入るときの ATR14。
# 0〜18日の真の値幅は2（高安の幅）、19日は max(2, |111−100|, |109−100|) = 11 なので
# atr[19] = (2 × 13 + 11) ÷ 14 = 37 ÷ 14
_ATR_AT_ENTRY = 37 / 14
_STOP = 110 - _ATR_AT_ENTRY  # atr_mult=1.0 の線（約107.36）


def _frame(close: list[float]) -> pd.DataFrame:
    values = np.array(close, dtype=float)
    index = pd.bdate_range("2024-01-01", periods=len(values))
    return pd.DataFrame(
        {"Open": values, "High": values + 1, "Low": values - 1, "Close": values}, index=index
    )


def _entered_frame(tail: list[float]) -> pd.DataFrame:
    """100 が19日、金曜 index[19] に110で、2日の線より上・ATR14 が出ていて入る形。"""
    return _frame([100.0] * 19 + [110.0] + tail)


@pytest.mark.parametrize("day_open", [109.0, math.nan, 0.0])
def test_stop_fills_at_line_when_open_above_or_unusable(day_open):
    ohlc = _entered_frame([111.0, 112.0, 113.0, 114.0])
    ohlc.loc[ohlc.index[21], ["Open", "Low"]] = [day_open, 105.0]  # 火曜に場中で線を割る

    equity = simulate_regime_leverage_with_stop(ohlc, 2.0, atr_mult=1.0, ma_window=2)

    monday = 1 + 2 * (111 / 110 - 1)
    tuesday = monday * (1 + 2 * (_STOP / 111 - 1))
    assert math.isclose(equity.iloc[19], 1.0)
    assert math.isclose(equity.iloc[20], monday)
    assert math.isclose(equity.iloc[21], tuesday)
    assert math.isclose(equity.iloc[23], tuesday)  # 出た後は現金


def test_equity_floors_at_zero_and_stays_zero():
    # 火曜に寄り90で出る（90 ÷ 111 − 1 は約 −18.9%、20倍で −378%）。金曜 index[24] は入り直す
    ohlc = _entered_frame([111.0, 112.0, 113.0, 114.0, 120.0, 121.0, 122.0, 123.0, 124.0, 125.0])
    ohlc.loc[ohlc.index[21], ["Open", "Low"]] = [90.0, 89.0]

    equity = simulate_regime_leverage_with_stop(ohlc, 20.0, atr_mult=1.0, ma_window=2)

    assert math.isclose(equity.iloc[20], 1 + 20 * (111 / 110 - 1))
    assert equity.iloc[21] == 0.0
    assert (equity.iloc[21:] == 0.0).all()


def test_week_end_stop_reenters_same_day_with_new_line():
    # 月〜木は 111〜114、金曜 index[24] は寄り112・安値100で線を割り、終値115で入り直す
    ohlc = _entered_frame([111.0, 112.0, 113.0, 114.0, 115.0, 116.0, 116.0, 116.0])
    ohlc.loc[ohlc.index[24], ["Open", "High", "Low"]] = [112.0, 116.0, 100.0]
    ohlc.loc[ohlc.index[25], "Low"] = 115.0
    ohlc.loc[ohlc.index[26], ["Open", "Low"]] = [116.0, 111.0]  # 古い線より上、新しい線より下

    equity = simulate_regime_leverage_with_stop(ohlc, 1.0, atr_mult=1.0, ma_window=2)

    # 20〜23日の真の値幅は2、24日は max(16, |116−114|, |100−114|) = 16
    atr = _ATR_AT_ENTRY
    for true_range in [2.0, 2.0, 2.0, 2.0, 16.0]:
        atr = (atr * 13 + true_range) / 14
    new_stop = 115 - atr  # 約111.56
    assert _STOP < 111.0 < new_stop

    thursday = 114 / 110
    friday = thursday * (_STOP / 114)  # 寄り112は線より上なので線の値段で出る
    monday = friday * (116 / 115)  # 金曜の終値で入り直している
    tuesday = monday * (new_stop / 116)  # 新しい線で出る
    assert math.isclose(equity.iloc[23], thursday)
    assert math.isclose(equity.iloc[24], friday)
    assert math.isclose(equity.iloc[25], monday)
    assert math.isclose(equity.iloc[26], tuesday)
    assert math.isclose(equity.iloc[27], tuesday)


def test_no_entry_on_week_end_before_atr_exists():
    # 毎日1ずつ上がり、どの金曜も終値は2日の線より上。ATR14 は index[13] から出る
    ohlc = _frame([100.0 + i for i in range(20)])

    equity = simulate_regime_leverage_with_stop(ohlc, 1.0, atr_mult=1.0, ma_window=2)

    # index[4]・[9] の金曜は ATR が無いので入らず、index[14] の金曜に114で入る（線は112）
    assert (equity.iloc[:15] == 1.0).all()
    assert math.isclose(equity.iloc[15], 115 / 114)
    assert math.isclose(equity.iloc[19], 119 / 114)


def test_week_end_below_ma_exits_from_next_day():
    # 金曜 index[24] の終値113は2日の線（113.5）より下。安値112は線より上なので損切りでは出ない
    ohlc = _entered_frame([111.0, 112.0, 113.0, 114.0, 113.0, 130.0, 90.0])

    equity = simulate_regime_leverage_with_stop(ohlc, 1.0, atr_mult=1.0, ma_window=2)

    friday = 113 / 110
    assert math.isclose(equity.iloc[24], friday)
    assert math.isclose(equity.iloc[25], friday)
    assert math.isclose(equity.iloc[26], friday)
