"""
prediction_accuracy に記録された production の予想と、取っておいた期間の production の予想を突き合わせる。

参考として結果に書くだけで、合否には使わない。記録の読み込みは holdout.py が行い、
読んだ DataFrame をここへ渡す（テストの holdout.load_prediction_accuracy の差し替えを効かせるため）。
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from src.domain.jp_market_holidays import is_jp_business_day
from src.prediction.backtest_promotion.required_market import REQUIRED_MARKET
from src.prediction.base_bar_date import _base_bar_date
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _is_trading_weekday(day: pd.Timestamp, market: str) -> bool:
    """取っておいた日より後の日が取引日になりうるか。jp は東証の表、ほかは平日で見る"""
    if market == REQUIRED_MARKET:
        return is_jp_business_day(day.date())
    return day.weekday() < 5


def snap_to_trading_day(
    base: Optional[str], market: str, market_days: list[pd.Timestamp]
) -> Optional[str]:
    """記録の基準の日を、その市場の取っておいた日のうち、その日以前の最後の取引日に寄せる。

    基準の日は暦の日で、月曜の朝の回は日曜、休場明けの朝の回は休場日になる（#3461）。
    取っておいた最後の日より後は、間に取引日になりうる日があれば寄せない（窓の外の記録）。

    Args:
        market_days: その市場の取っておいた日（昇順）
    """
    if base is None or not market_days:
        return None
    day = pd.Timestamp(base)
    earlier = [d for d in market_days if d <= day]
    if not earlier:
        return None
    snapped = earlier[-1]
    if snapped == market_days[-1] and snapped < day:
        between = pd.date_range(snapped + pd.Timedelta(days=1), day)
        if any(_is_trading_weekday(d, market) for d in between):
            return None
    return snapped.strftime("%Y-%m-%d")


def match_recorded_reference(
    backtest_production: pd.DataFrame, recorded: Optional[pd.DataFrame]
) -> dict:
    """prediction_accuracy の production（horizon=1）の記録と、この道の production を突き合わせる。

    記録の基準の日は、同じ市場の取っておいた日のうちその日以前の最後の取引日に寄せる（#3461）。
    同じ (market, symbol, 寄せた日) が何回も記録されていれば新しい回を使う。参考のみ。
    n_unmatched は取っておいた日に寄せたがその銘柄の行が無い記録、n_outside_window は
    取っておいた日に寄せられない記録の数。

    Args:
        backtest_production: この道の production の予想（market, symbol, date, predicted_ratio）
        recorded: load_prediction_accuracy で読んだ記録
    """
    empty = {
        "n_matched": 0,
        "direction_agreement": None,
        "median_ratio_diff": None,
        "n_unmatched": 0,
        "n_outside_window": 0,
    }
    if recorded is None or recorded.empty or backtest_production.empty:
        return empty
    if not {"market", "symbol", "predicted_at", "predicted_ratio"}.issubset(recorded.columns):
        return empty

    market_days = {
        str(market): sorted(pd.to_datetime(group["date"]).unique())
        for market, group in backtest_production.groupby("market")
    }
    days: list[Optional[str]] = []
    for predicted_at, market in zip(recorded["predicted_at"], recorded["market"]):
        try:
            base: Optional[str] = _base_bar_date(str(predicted_at), str(market)).strftime(
                "%Y-%m-%d"
            )
        except ValueError:
            base = None
        days.append(snap_to_trading_day(base, str(market), market_days.get(str(market), [])))
    recorded = recorded.assign(date=days, recorded_ratio=recorded["predicted_ratio"])
    recorded = recorded.dropna(subset=["recorded_ratio"])
    n_outside = int(recorded["date"].isna().sum())
    recorded = recorded.dropna(subset=["date"])
    recorded = recorded.sort_values("predicted_at", ascending=False).drop_duplicates(
        subset=["market", "symbol", "date"], keep="first"
    )
    merged = backtest_production.merge(
        recorded[["market", "symbol", "date", "recorded_ratio"]],
        on=["market", "symbol", "date"],
        how="inner",
    )
    n_unmatched = int(len(recorded) - len(merged))
    logger.info(
        "本番の記録との突き合わせ: matched=%d unmatched=%d outside_window=%d",
        len(merged),
        n_unmatched,
        n_outside,
    )
    if merged.empty:
        empty.update(n_unmatched=n_unmatched, n_outside_window=n_outside)
        return empty
    recorded_ratio = pd.to_numeric(merged["recorded_ratio"], errors="coerce")
    backtest_ratio = merged["predicted_ratio"].astype(float)
    return {
        "n_matched": int(len(merged)),
        "direction_agreement": float(((recorded_ratio >= 0) == (backtest_ratio >= 0)).mean()),
        "median_ratio_diff": float((recorded_ratio - backtest_ratio).median()),
        "n_unmatched": n_unmatched,
        "n_outside_window": n_outside,
    }
