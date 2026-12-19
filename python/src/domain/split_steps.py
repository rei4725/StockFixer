"""
分割の段差の判定（#1492・#2031・#2035）

前日比の終値が極端な足を段差とし、比が単純な分割・併合の比に近く最新の足に近い段差を
記録待ちの分割とみなす。market_data の取り直し（split_refetch）と prediction の採点が
同じ判定を使うため、shared kernel に置く。
"""

from datetime import date
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from src.domain.business_days import count_business_days_behind, count_us_business_days_behind

# 前日比の終値がこの範囲の外の足を段差とみなす
PRICE_STEP_MIN_RATIO = 0.55
PRICE_STEP_MAX_RATIO = 1.8
# 取り直した後に残る段差は、この営業日数以内に分割の記録があれば分割の残りとみなす（#1492）
SPLIT_RECORD_NEAR_WEEKDAYS = 5
# 段差の比と分割の比（またはその逆数）の積がこの割合を超えて 1 からずれなければ、比が近いとみなす
SPLIT_RATIO_TOLERANCE = 0.05


def day_index(index: pd.Index) -> pd.DatetimeIndex:
    """取引所の日付（タイムゾーン無しの 0 時）にそろえた index を返す。"""
    days = pd.DatetimeIndex(pd.to_datetime(index))
    if days.tz is not None:
        days = days.tz_localize(None)
    return days.normalize()


def find_price_steps(df: Optional[pd.DataFrame]) -> List[Tuple[str, float]]:
    """前日比の終値が極端な足の (日付, 比) を返す。"""
    if df is None or df.empty or "Close" not in df.columns:
        return []
    close = pd.to_numeric(df["Close"], errors="coerce").dropna()
    ratios = (close / close.shift(1)).iloc[1:]
    steps = ratios[(ratios < PRICE_STEP_MIN_RATIO) | (ratios > PRICE_STEP_MAX_RATIO)]
    days = day_index(steps.index)
    return [(day.strftime("%Y-%m-%d"), float(r)) for day, r in zip(days, steps)]


def warmup_after_steps(
    warmup: Optional[pd.DataFrame], df: Optional[pd.DataFrame]
) -> Optional[pd.DataFrame]:
    """
    週足・月足の暖めの足のうち、最後の分割の比の段差より後の足だけを返す（#3252）。

    窓 df より前の暖めの足の中と、暖めの最後の足と窓の最初の足の間を、find_price_steps と
    同じ線で見る。段差の日の足は段差の後の値段なので残す。窓の最初の足が段差なら空を返す。
    段差が無ければ（判定できないときも）warmup をそのまま返す。
    """
    if warmup is None or warmup.empty or df is None or df.empty:
        return warmup
    if "Close" not in warmup.columns or "Close" not in df.columns:
        return warmup
    warm_days = day_index(warmup.index)
    first_day = day_index(df.index).min()
    prior = warm_days < first_day
    first_close = df["Close"].to_numpy()[day_index(df.index) == first_day][:1]
    closes = pd.Series(
        np.concatenate([warmup["Close"].to_numpy()[prior], first_close]),
        index=warm_days[prior].append(pd.DatetimeIndex([first_day])),
    ).sort_index()
    steps = find_price_steps(closes.to_frame("Close"))
    if not steps:
        return warmup
    return warmup[warm_days >= pd.Timestamp(steps[-1][0])]


def _business_days_apart(
    step_day: np.datetime64, latest_day: np.datetime64, market: Optional[str]
) -> int:
    """段差の日と最新の足の日の間の営業日の数。jp・us はその市場の休場日も除く（#3511）。"""
    if market not in ("jp", "us"):
        return abs(int(np.busday_count(step_day, latest_day)))
    first, last = sorted(
        (
            np.datetime64(step_day, "D").astype(date),
            np.datetime64(latest_day, "D").astype(date),
        )
    )
    if market == "jp":
        return count_business_days_behind(first, last, "jp")
    return count_us_business_days_behind(first, last)


def business_days_apart(day_a: np.datetime64, day_b: np.datetime64, market: Optional[str]) -> int:
    """2つの日の間の営業日の数（順は問わない）。jp・us はその市場の休場日も除く（#3614）。"""
    return _business_days_apart(day_a, day_b, market)


def is_pending_split(
    step_day: np.datetime64,
    ratio: float,
    latest_day: np.datetime64,
    market: Optional[str] = None,
) -> bool:
    """
    記録がまだ無い分割・併合とみなす段差か（#2031）。

    yfinance は分割の記録と過去の足の調整を数日遅れて入れることがある。比が単純な分割・併合の比
    （1/n か n、n=2〜10）に SPLIT_RATIO_TOLERANCE の内で近く、段差の日が最新の足から
    SPLIT_RECORD_NEAR_WEEKDAYS 営業日以内なら、記録待ちの分割とする。それを過ぎても記録が
    来なければ本当の値動きとする。market が jp・us なら、営業日は domain/business_days の
    その市場の数え方で数え、休場日を数えない。ほかと None は土日だけを除く（#3511）。
    """
    if _business_days_apart(step_day, latest_day, market) > SPLIT_RECORD_NEAR_WEEKDAYS:
        return False
    return any(
        min(abs(ratio * n - 1.0), abs(ratio / n - 1.0)) <= SPLIT_RATIO_TOLERANCE
        for n in range(2, 11)
    )


def pending_split_steps(
    df: Optional[pd.DataFrame], latest: pd.Timestamp, market: Optional[str] = None
) -> List[Tuple[str, float]]:
    """
    df の足の段差のうち、最新の足の日 latest から見て記録待ちの分割とみなすものを返す（#2035）。

    market を渡すと、その市場の営業日で段差の日から latest までを数える（#3511）。
    """
    latest_day = day_index(pd.DatetimeIndex([latest]))[0].to_datetime64().astype("datetime64[D]")
    return [
        (day, ratio)
        for day, ratio in find_price_steps(df)
        if is_pending_split(np.datetime64(day, "D"), ratio, latest_day, market)
    ]
