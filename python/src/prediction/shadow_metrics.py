"""
シャドーモード評価の指標計算ヘルパー（I/O なし）

shadow_evaluation.evaluate_shadow_models と promotion_gate が使う、DB もファイルも読まない
純な関数を置く（#2537 で shadow_evaluation.py から移した。本文は変えていない）。
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd

from src.prediction.baseline_metrics import baseline_metrics
from src.prediction.challenger_window import _day_series
from src.prediction.rank_corr_tstat import (
    DAILY_RANK_CORR_N_DAYS_KEY,
    DAILY_RANK_CORR_N_TRADING_DAYS_KEY,
    DAILY_RANK_CORR_T_KEY,
    daily_rank_corr_tstat,
)

# ---------------------------------------------------------------------------
# 指標計算ヘルパー
# ---------------------------------------------------------------------------


def _compute_hit_rate(df: pd.DataFrame) -> Optional[float]:
    """direction_match 列から Hit Rate を計算する。"""
    if df.empty or "direction_match" not in df.columns:
        return None
    valid = df["direction_match"].dropna()
    if valid.empty:
        return None
    return float(valid.astype(float).mean())


def _compute_sharpe(df: pd.DataFrame) -> Optional[float]:
    """predicted_ratio 列から Sharpe Ratio を計算する（年率換算なし・簡易版）。

    シグナルとして predicted_ratio の符号で方向判断し、
    actual_ratio × sign(predicted_ratio) をリターン系列として使う。
    """
    if df.empty:
        return None
    required = {"predicted_ratio", "actual_ratio"}
    if not required.issubset(df.columns):
        return None

    valid = df[["predicted_ratio", "actual_ratio"]].dropna()
    if len(valid) < 2:
        return None

    # 予測方向に従った実現リターン（ゼロの場合は正方向として扱う）
    signs = np.where(valid["predicted_ratio"] >= 0, 1.0, -1.0)
    returns = valid["actual_ratio"] * signs
    mean_ret = returns.mean()
    std_ret = returns.std(ddof=1)
    if std_ret == 0 or math.isnan(std_ret):
        return None
    return float(mean_ret / std_ret)


def _better(chal_val: Optional[float], prod_val: Optional[float]) -> bool:
    if chal_val is None or prod_val is None:
        return False
    return chal_val > prod_val


def _not_worse(chal_val: Optional[float], prod_val: Optional[float]) -> bool:
    if chal_val is None or prod_val is None:
        return False
    return chal_val >= prod_val


def _single_symbol(*frames: pd.DataFrame) -> bool:
    """どの表も (market, symbol) が1つ以下なら True（銘柄の間の順位相関を測れない比べ）。"""
    for df in frames:
        keys = [c for c in ("market", "symbol") if c in df.columns]
        if df.empty:
            continue
        if not keys or len(df[keys].drop_duplicates()) > 1:
            return False
    return True


def _with_market_day(df: pd.DataFrame) -> pd.DataFrame:
    """日ごとの物差しの束ねの鍵（市場と取引日）を date の列に付けた写しを返す（#2072）。

    1回の予想は jp と us を同じ predicted_at で書くので、回の時刻で束ねると市場の間の水準の差を
    銘柄の並べの腕と取り違える。取引日の決め方は影の比べの窓（challenger_window）と同じ。
    """
    if df.empty or "predicted_at" not in df.columns:
        return df
    days = _day_series(df)
    if "market" in df.columns:
        days = df["market"].astype(str) + ":" + days
    return df.assign(date=days)


def _rank_corr_t_fields(role: str, df: pd.DataFrame, horizon: int) -> dict:
    """role の日ごとの順位相関の t と日数を、全体と市場ごとの欄にして返す（#2519）。

    鍵: <role>_daily_rank_corr_t・<role>_daily_rank_corr_n_days・
    <role>_daily_rank_corr_n_trading_days（全体、取引日の数は #2941）と
    <role>_daily_rank_corr_by_market（市場 → 順位相関の平均・t・日数・取引日の数）。
    """
    rows = _with_market_day(df)
    overall = daily_rank_corr_tstat(rows, horizon)
    by_market: dict = {}
    if not rows.empty and "market" in rows.columns:
        for market, group in rows.groupby(rows["market"].astype(str), sort=True):
            by_market[str(market)] = {
                "daily_rank_corr": baseline_metrics(group)["daily_rank_corr"],
                **daily_rank_corr_tstat(group, horizon),
            }
    return {
        f"{role}_{DAILY_RANK_CORR_T_KEY}": overall[DAILY_RANK_CORR_T_KEY],
        f"{role}_{DAILY_RANK_CORR_N_DAYS_KEY}": overall[DAILY_RANK_CORR_N_DAYS_KEY],
        f"{role}_{DAILY_RANK_CORR_N_TRADING_DAYS_KEY}": overall[DAILY_RANK_CORR_N_TRADING_DAYS_KEY],
        f"{role}_daily_rank_corr_by_market": by_market,
    }
