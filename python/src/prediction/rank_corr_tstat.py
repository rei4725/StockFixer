"""日ごとの順位相関の平均が偶然のぶれかを見る Newey-West の t（#2519）。

日ごとの順位相関（baseline_metrics の daily_rank_corr、同じ市場・取引日の銘柄の間の Spearman）の
列から、平均と Newey-West の t を出す。ラグは horizon - 1（1日先は 0）。h 日先の予想は、
隣り合う日の実際の動きが h-1 日分重なるので、日ごとの値が互いに相関する。

- 長期の分散: gamma_0 + 2 * sum_{k=1..L} (1 - k / (L + 1)) * gamma_k（Bartlett の重み）
  gamma_k = (1 / n) * sum_{t=k..n-1} (x_t - 平均) * (x_{t-k} - 平均)
- t = 平均 / sqrt(長期の分散 / n)。ラグ0は平均を標準誤差（母分散 / n の平方根）で割った値、
  ラグ1は gamma_0 + gamma_1 を長期の分散とした値になる
- 日が2日より少ない・値がみな同じ・長期の分散が0以下のときは t を出せないので None（0 にしない）
- 値の元になった別々の取引日（市場を問わない）が5日（1週の取引日）より少ないときも None
  （#2941、#3510）。同じ取引日の jp と us の値は、互いに独り立ちした観測と見なせないため。
  線を5日に置くのは、値が少ない t は自由度が小さく、t が 2 を越えるかの線では読めないため
  （値2つの t の5%の線は約12.7）。数えた取引日の数は daily_rank_corr_n_trading_days に置く。
  daily_rank_corr_n_days は今のとおり市場と取引日の組の数

判定（昇格・影の比べの勝ち）には使わない。記録に並べるだけ。
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import pandas as pd

from src.domain.rank_corr_t_window import MIN_RANK_CORR_T_TRADING_DAYS
from src.prediction.baseline_metrics import daily_rank_corr_items

DAILY_RANK_CORR_T_KEY = "daily_rank_corr_t"
DAILY_RANK_CORR_N_DAYS_KEY = "daily_rank_corr_n_days"
DAILY_RANK_CORR_N_TRADING_DAYS_KEY = "daily_rank_corr_n_trading_days"
# t を出すのに要る、別々の取引日の数の下限（1週の取引日、#3510）。読み返しの表と同じ線を
# 使うため、値は domain に1か所で置く（#3622）
_MIN_TRADING_DAYS = MIN_RANK_CORR_T_TRADING_DAYS
# これより狭い幅の列は、値がみな同じと見なす（順位相関は -1 から 1 の値）
_SAME_VALUE_SPREAD = 1e-12


def newey_west_t(values: Sequence[float], lag: int) -> Optional[float]:
    """値の列（時刻の順）の平均の Newey-West の t を返す。出せないときは None。

    Args:
        values: 日の順に並べた値
        lag: 自己共分散を足すラグの数（負は 0、n - 1 より大きければ n - 1 に切る）
    """
    n = len(values)
    # 値がみな同じ列は、丸めで残る 1e-17 の桁の偏差から巨大な t が出るので測らない
    if n < 2 or max(values) - min(values) <= _SAME_VALUE_SPREAD:
        return None
    lag = max(0, min(int(lag), n - 1))
    mean = sum(values) / n
    dev = [v - mean for v in values]
    long_run_var = sum(d * d for d in dev) / n
    for k in range(1, lag + 1):
        gamma = sum(dev[t] * dev[t - k] for t in range(k, n)) / n
        long_run_var += 2.0 * (1.0 - k / (lag + 1)) * gamma
    if not math.isfinite(long_run_var) or long_run_var <= 0:
        return None
    t_stat = mean / math.sqrt(long_run_var / n)
    return float(t_stat) if math.isfinite(t_stat) else None


def _day_order(key: str) -> tuple[str, str]:
    """日の鍵（市場:取引日 か 取引日）を (取引日, 市場) の順の鍵にする。"""
    market, sep, day = key.partition(":")
    return (day, market) if sep else (key, "")


def daily_rank_corr_tstat(rows: pd.DataFrame, horizon: int) -> dict:
    """行の日ごとの順位相関の Newey-West の t と、数えた日数・取引日の数を返す。

    日は取引日の順に並べ、同じ取引日の市場は市場の名前の順に並べる。
    別々の取引日が5日より少なければ、市場と取引日の組が2つ以上あっても t は None（#2941、#3510）。

    Args:
        rows: predicted_ratio・actual_ratio と日の列（date か predicted_at）を持つ行
        horizon: 予想の何日先か（ラグは horizon - 1）

    Returns:
        {"daily_rank_corr_t": float | None, "daily_rank_corr_n_days": int,
        "daily_rank_corr_n_trading_days": int}
    """
    items = sorted(daily_rank_corr_items(rows), key=lambda item: _day_order(item[0]))
    values = [corr for _, corr in items]
    n_trading_days = len({_day_order(key)[0] for key, _ in items})
    t_stat = newey_west_t(values, horizon - 1) if n_trading_days >= _MIN_TRADING_DAYS else None
    return {
        DAILY_RANK_CORR_T_KEY: t_stat,
        DAILY_RANK_CORR_N_DAYS_KEY: len(values),
        DAILY_RANK_CORR_N_TRADING_DAYS_KEY: n_trading_days,
    }
