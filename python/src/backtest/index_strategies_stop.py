"""レジームレバレッジ戦略に ATR の初期損切りを足した形の、純粋なバックテストの計算（#2227）。

index_strategies.simulate_regime_leverage と同じ決め方（週の最後の営業日の終値と200日線、
決めた次の営業日から持つ）に、本番の日次の判定と同じ初期損切りを足す。週の最後の営業日は
index_strategies.week_end_flags を同じく使って決める。

- 入る日（週の最後の営業日）の終値から「倍率 × ATR14」下に損切りの線を引く
- 持っている日の安値が線以下なら、その日に線の値段（寄りが線より下なら始値）で出る
- 出た後は、次の週の判定まで現金にする

本番の発注の道からは呼ばれない。日次の OHLC を受け取り、資産の曲線を返すだけである。
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.backtest.index_strategies import TRADING_DAYS_PER_YEAR, week_end_flags

ATR_PERIOD = 14


def wilder_atr(ohlc: pd.DataFrame, period: int = ATR_PERIOD) -> pd.Series:
    """Wilder のならし方の ATR を返す（初めの period 日の真の値幅の平均を種にする）。"""
    high = ohlc["High"].to_numpy(dtype=float)
    low = ohlc["Low"].to_numpy(dtype=float)
    close = ohlc["Close"].to_numpy(dtype=float)
    prev_close = np.concatenate([[np.nan], close[:-1]])
    true_range = np.nanmax(
        np.vstack([high - low, np.abs(high - prev_close), np.abs(low - prev_close)]), axis=0
    )
    atr = np.full(len(close), np.nan)
    if len(close) >= period:
        atr[period - 1] = true_range[:period].mean()
        for i in range(period, len(close)):
            atr[i] = (atr[i - 1] * (period - 1) + true_range[i]) / period
    return pd.Series(atr, index=ohlc.index)


def _stop_fill_price(stop: float, day_open: float) -> float:
    """損切りの約定の値段。寄りが線より下なら始値、始値が使えなければ線の値段にする。"""
    if math.isnan(day_open) or day_open <= 0:
        return stop
    return min(stop, day_open)


def simulate_regime_leverage_with_stop(
    ohlc: pd.DataFrame,
    leverage: float,
    atr_mult: float,
    annual_interest: float = 0.0,
    ma_window: int = 200,
    one_way_cost: float = 0.0,
) -> pd.Series:
    """ATR の初期損切りを足したレジームレバレッジ戦略の資産の曲線（初めを1.0）を返す。

    ohlc は Open・High・Low・Close の列を持つ日次の表。持つ日は「倍率×騰落 − 借りた分の金利」、
    持たない日は0で数える。資産が0以下になったら0で止める。週の最後の営業日に損切りで
    出た回は、その日の終値の判定で入り直せる（判定は終値で、損切りはその前の場中のため）。
    one_way_cost は片道の売買の費用の率で、simulate_regime_leverage と同じく、持つ量が
    変わった日に変わった量（倍率）×率をその日の騰落から引く。週の判定で入る・出るときは
    持つ量が変わる次の営業日、損切りで出るときはその日に引く。0 なら前と同じ曲線（#3187）。
    """
    close = ohlc["Close"].to_numpy(dtype=float)
    low = ohlc["Low"].to_numpy(dtype=float)
    day_open = ohlc["Open"].to_numpy(dtype=float)
    ma = ohlc["Close"].rolling(ma_window, min_periods=ma_window).mean().to_numpy()
    atr = wilder_atr(ohlc).to_numpy()
    is_week_end = week_end_flags(ohlc.index).to_numpy()
    borrow_cost = max(leverage - 1.0, 0.0) * annual_interest / TRADING_DAYS_PER_YEAR
    trade_cost = leverage * one_way_cost

    holding = False
    stop = math.nan
    equity = 1.0
    pending_cost = 0.0  # 週の判定で入る・出る費用。持つ量が変わる次の営業日に引く
    values = []
    for i in range(len(close)):
        if i > 0 and holding:
            cost = pending_cost
            if low[i] <= stop:
                day_return = _stop_fill_price(stop, day_open[i]) / close[i - 1] - 1
                holding = False
                cost += trade_cost
            else:
                day_return = close[i] / close[i - 1] - 1
            equity = max(equity * (1 + leverage * day_return - borrow_cost - cost), 0.0)
        elif pending_cost:
            equity = max(equity * (1 - pending_cost), 0.0)
        pending_cost = 0.0
        values.append(equity)
        if is_week_end[i]:
            up = not math.isnan(ma[i]) and close[i] > ma[i]
            if holding and not up:
                holding = False
                pending_cost = trade_cost
            elif not holding and up and not math.isnan(atr[i]):
                holding = True
                stop = close[i] - atr_mult * atr[i]
                pending_cost = trade_cost
    return pd.Series(values, index=ohlc.index, dtype=float)
