"""指数の流れの2つの戦略を長い期間で比べるための、純粋なバックテストの計算（#2208）。

本番の発注の道（trading/allocation_strategy・trading/regime_leverage_strategy）からは
呼ばれない。日次の終値の列を受け取り、資産の曲線と落ち込みの数字を返すだけで、DB にも
発注にも触れない。

- 配分戦略: レバレッジの指数（TQQQ か QQQ の日次の騰落を3倍にした合成）と短期債を
  決めた比率で持ち、決めた営業日の数ごとに比率へ戻す
- レジームレバレッジ戦略: 週の最後の営業日の終値が200日線より上なら、次の営業日から
  指数を決めた倍率で持ち、下なら現金にする（初期損切り・マージンコールは入れない）
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

TRADING_DAYS_PER_YEAR = 252
VOL_TARGET_CAP = 2.0
VOL_WINDOW = 20


@dataclass(frozen=True)
class DrawdownStats:
    """資産の曲線の成績（年率・最大の落ち込み・戻るまでの日数・Calmar）。"""

    cagr: float
    max_drawdown: float
    max_recovery_days: int
    calmar: float


def synthetic_leveraged_returns(
    returns: pd.Series, leverage: float, annual_cost: float = 0.0
) -> pd.Series:
    """日次の騰落を倍率で掛け、年率の費用を営業日で割って引いた合成の騰落を返す。"""
    return returns * leverage - annual_cost / TRADING_DAYS_PER_YEAR


def simulate_allocation(
    lev_returns: pd.Series,
    bond_returns: pd.Series,
    lev_ratio: float,
    rebalance_days: int,
) -> pd.Series:
    """配分戦略の資産の曲線（初めを1.0）を返す。rebalance_days 営業日ごとに比率へ戻す。"""
    if not 0 <= lev_ratio <= 1:
        raise ValueError(f"lev_ratio は0から1の間にする（{lev_ratio}）")
    if rebalance_days <= 0:
        raise ValueError(f"rebalance_days は正にする（{rebalance_days}）")
    frame = pd.concat([lev_returns, bond_returns], axis=1, join="inner").fillna(0.0)
    lev_value = lev_ratio
    bond_value = 1.0 - lev_ratio
    values = []
    for i, (lev_r, bond_r) in enumerate(frame.itertuples(index=False, name=None)):
        lev_value *= 1 + lev_r
        bond_value *= 1 + bond_r
        total = lev_value + bond_value
        values.append(total)
        if (i + 1) % rebalance_days == 0:
            lev_value = total * lev_ratio
            bond_value = total * (1 - lev_ratio)
    return pd.Series(values, index=frame.index, dtype=float)


def week_end_flags(index: pd.Index) -> pd.Series:
    """日の並びの各日が週の最後の営業日かを返す（#3101）。

    週は金曜で区切る（W-FRI）。次の行と週が違えば、その日を週の最後とみなす。金曜が休みの
    週は木曜が、並びの最後の日は曜日によらず週の最後になる。返す値の添字は index と同じ。
    """
    week_key = index.to_series().dt.to_period("W-FRI")
    return week_key != week_key.shift(-1)


def regime_exposure(close: pd.Series, ma_window: int = 200, daily: bool = False) -> pd.Series:
    """各営業日に持つかどうか（1.0 か 0.0）を返す。

    週の最後の営業日の終値と200日線で決め、決めた次の営業日から次の週の判定まで続ける
    （判定の日の騰落には乗らない。先読みをしない）。200日線が出るまでは持たない。
    daily が True なら毎日の終値で決め、線を割った日の次の営業日から現金にする（#2748）。
    """
    ma = close.rolling(ma_window, min_periods=ma_window).mean()
    up = (close > ma) & ma.notna()
    if daily:
        return up.astype(float).shift(1).fillna(0.0)
    is_week_end = week_end_flags(close.index)
    signal = pd.Series(float("nan"), index=close.index)
    signal[is_week_end] = up[is_week_end].astype(float)
    return signal.ffill().shift(1).fillna(0.0)


def vol_target_multiplier(
    close: pd.Series,
    target_vol: float,
    cap: float = VOL_TARGET_CAP,
    window: int = VOL_WINDOW,
) -> pd.Series:
    """引け t までの値で決めた、荒さに合わせた倍率 min(上限, 目標の荒さ / 荒さ) を返す（#2748）。

    荒さは日々の騰落の直近 window 日の標準偏差×√252（research/sfr/vol_target.py の ma_vt と
    同じ）。荒さが出るまでと荒さが0の日は0にする。まだ遅らせていない（使う側で1日遅らせる）。
    """
    vol = close.pct_change().rolling(window, min_periods=window).std() * TRADING_DAYS_PER_YEAR**0.5
    mult = (target_vol / vol.where(vol > 0)).clip(upper=cap)
    return mult.fillna(0.0)


def _regime_leverage_series(
    close: pd.Series, leverage: float, target_vol: Optional[float]
) -> pd.Series:
    """各営業日の倍率（決まった leverage か、前の日までで決めた荒さの倍率）を返す。"""
    if target_vol is None:
        return pd.Series(leverage, index=close.index, dtype=float)
    return vol_target_multiplier(close, target_vol).shift(1).fillna(0.0)


def regime_position(
    close: pd.Series,
    leverage: float,
    ma_window: int = 200,
    daily: bool = False,
    target_vol: Optional[float] = None,
) -> pd.Series:
    """各営業日に持つ量（持つかどうか×倍率。資産に対する割合）を返す（#3165）。"""
    exposure = regime_exposure(close, ma_window, daily)
    return exposure * _regime_leverage_series(close, leverage, target_vol)


def position_changes(position: pd.Series) -> pd.Series:
    """前の日から変わった量の絶対値を返す（初めの日の前は持たないとみなす。#3165）。"""
    return (position - position.shift(1, fill_value=0.0)).abs()


def simulate_regime_leverage(
    close: pd.Series,
    leverage: float,
    annual_interest: float = 0.0,
    ma_window: int = 200,
    daily: bool = False,
    target_vol: Optional[float] = None,
    one_way_cost: float = 0.0,
) -> pd.Series:
    """レジームレバレッジ戦略の資産の曲線（初めを1.0）を返す。

    持つ日は「倍率×騰落 − 借りた分（倍率−1）の金利」、持たない日は0（現金）で数える。
    倍率が1.0より小さい日は借りないので金利は0。daily は regime_exposure の日の判定。
    target_vol を渡すと、倍率は leverage でなく、前の日の終値までで決めた
    vol_target_multiplier（上限 VOL_TARGET_CAP）にする（#2748）。
    one_way_cost は片道の売買の費用の率。持つ量が前の日から変わった日に、変わった量の
    絶対値×率をその日の騰落から引く。0 なら費用を引く前と同じ曲線になる（#3165）。
    """
    returns = close.pct_change().fillna(0.0)
    exposure = regime_exposure(close, ma_window, daily)
    lev = _regime_leverage_series(close, leverage, target_vol)
    borrow_cost = (lev - 1.0).clip(lower=0.0) * annual_interest / TRADING_DAYS_PER_YEAR
    daily_returns = exposure * (returns * lev - borrow_cost)
    if one_way_cost:
        daily_returns = daily_returns - position_changes(exposure * lev) * one_way_cost
    return (1 + daily_returns).cumprod()


def buy_and_hold(close: pd.Series) -> pd.Series:
    """買い持ちの資産の曲線（初めを1.0）を返す。"""
    return close / close.iloc[0]


def drawdown_stats(equity: pd.Series) -> DrawdownStats:
    """資産の曲線から、年率・最大の落ち込み（正の割合）・戻るまでの最長の暦日数・Calmar を返す。

    戻るまでの日数は、高値を付けた日から、その高値に戻った日までの暦日数。終わりまで
    戻らないときは終わりの日までを数える。
    """
    if len(equity) < 2:
        raise ValueError("資産の曲線は2日以上にする")
    peak = equity.cummax()
    drawdown = 1 - equity / peak
    max_dd = float(drawdown.max())

    longest = 0
    peak_date = equity.index[0]
    peak_value = float(equity.iloc[0])
    in_drawdown = False
    for when, value in equity.items():
        if value >= peak_value:
            if in_drawdown:
                longest = max(longest, (when - peak_date).days)
            in_drawdown = False
            peak_date = when
            peak_value = float(value)
        else:
            in_drawdown = True
    if in_drawdown:
        longest = max(longest, (equity.index[-1] - peak_date).days)

    years = (equity.index[-1] - equity.index[0]).days / 365.25
    cagr = float((equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1) if years > 0 else 0.0
    calmar = cagr / max_dd if max_dd > 0 else float("inf")
    return DrawdownStats(cagr=cagr, max_drawdown=max_dd, max_recovery_days=longest, calmar=calmar)
