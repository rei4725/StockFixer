"""
週次 Hit Rate トレンド監視・モデルドリフト検知（R-274）

prediction_accuracy テーブルの Hit Rate を週次集計し、
過去 N 週平均から閾値以上低下したらドリフトとして検知する。

設定: config/settings.py の DRIFT_ALERT_WEEKS / DRIFT_ALERT_THRESHOLD
"""

from __future__ import annotations

from datetime import datetime
from typing import NamedTuple, Optional

import pandas as pd

from src.prediction.backtest_promotion.judge import UP_RATE_HIGH, UP_RATE_LOW
from src.prediction.db import jst_day, load_weekly_accuracy_snapshots
from src.prediction.types import DriftMonitorResult, MarketDriftResult  # noqa: F401
from src.utils.db._connection import _db_connection
from src.utils.logger import get_logger

logger = get_logger(__name__)

# 月報に市場ごとの行を必ず出す市場（データ不足でも N/A の行を出す。#2673）
_MARKETS = ("jp", "us")

# 予想の向きが片寄った週を含むため判定しない印（#3389）
SKIP_REASON_ONE_SIDED = "予想の向きの片寄り"


def _load_weekly_hit_rates_from_snapshots(n_weeks: int) -> pd.DataFrame:
    """accuracy_weekly_snapshots から週次 Hit Rate を取得する。

    読み込みの失敗はデータ不足に倒さず投げる（月報の検査失敗に届ける。#2427）。

    hit_rate は銘柄ごとの direction_accuracy を n_samples で重み付けした平均（#3623。
    n_samples が無ければ単純平均）。n_symbols は週の行数、
    n_samples は週の n_samples の合計（列が無ければ欠け。#2506）。

    Returns:
        DataFrame [week_start, hit_rate, n_symbols, n_samples] (week_start 降順)。
        空の場合は空 DataFrame。
    """
    snap = load_weekly_accuracy_snapshots(n_weeks=n_weeks, raise_on_error=True)
    return _weekly_from_snapshots(snap)


def _weighted_hit_rate(snap: pd.DataFrame, keys) -> pd.Series:
    """束ねた行の direction_accuracy を n_samples で重み付けした平均（#3623）。

    直接集計の道（hits / n）と同じ物差しにする。n_samples の列が無いか、
    束の n_samples が全部欠け（または合計0）のときは銘柄ごとの単純平均に倒す。
    """
    simple = snap.groupby(keys)["direction_accuracy"].mean()
    if "n_samples" not in snap.columns:
        return simple
    acc = pd.to_numeric(snap["direction_accuracy"], errors="coerce")
    n = pd.to_numeric(snap["n_samples"], errors="coerce")
    valid = acc.notna() & n.notna() & (n > 0)
    weights = snap.assign(_w=n.where(valid), _wa=(acc * n).where(valid)).groupby(keys)
    total = weights["_w"].sum(min_count=1)
    weighted = weights["_wa"].sum(min_count=1) / total
    return weighted.where(total > 0, simple)


def _weekly_from_snapshots(snap: pd.DataFrame, by_market: bool = False) -> pd.DataFrame:
    """スナップショットの行を週（by_market なら市場と週）で束ねる。

    by_market のとき market の列が無ければ空の表を返す（市場ごとの行はデータ不足。#2673）。
    """
    if snap.empty or "direction_accuracy" not in snap.columns:
        return pd.DataFrame()
    if by_market and "market" not in snap.columns:
        return pd.DataFrame()

    keys = ["market", "week_start"] if by_market else "week_start"
    grouped = snap.groupby(keys)
    weekly = _weighted_hit_rate(snap, keys).rename("hit_rate").to_frame()
    weekly["n_symbols"] = grouped.size()
    if "n_samples" in snap.columns:
        weekly["n_samples"] = grouped["n_samples"].sum(min_count=1)
    else:
        weekly["n_samples"] = None
    weekly = weekly.reset_index().sort_values("week_start", ascending=False).reset_index(drop=True)
    return weekly


def _load_weekly_hit_rates_direct(
    n_weeks: int, horizon: int, model_name: str = "production", by_market: bool = False
) -> pd.DataFrame:
    """prediction_accuracy テーブルを直接集計し週次 Hit Rate を返す（フォールバック）。

    週は予想した日（predicted_at）で分ける。checked_at は採点し直しのたびに
    今に書き換わり、古い予想も最新の週に寄るため使わない（#1023）。
    predicted_at は UTC で、JST 月曜 07:30 の回は UTC では日曜になるため、
    週の記録（load_weekly_accuracy_summary）と同じ JST の日付で週に切る（#1239）。
    週の記録と同じく、model_name の採点だけで集計する（challenger を混ぜない。#1253）。
    読み込みの失敗はデータ不足（空の表）に倒さず投げる（#2427）。
    by_market のときは market でも束ね、市場ごとに直近 n_weeks 週を返す（#2673）。

    Returns:
        DataFrame [week_start, hit_rate, n_symbols, n_samples] (week_start 降順)。
        by_market なら先頭に market の列が付く。
        n_symbols はこの道では数えないため欠け、n_samples は週の n（#2506）。
        空の場合は空 DataFrame。
    """
    market_col = "market, " if by_market else ""
    with _db_connection() as con:
        try:
            runs = pd.read_sql(
                f"""
                SELECT
                    {market_col}predicted_at,
                    SUM(CAST(direction_match AS INTEGER)) AS hits,
                    COUNT(*) AS n
                FROM prediction_accuracy
                WHERE horizon = %s AND model_name = %s
                  AND direction_match IS NOT NULL
                GROUP BY {market_col}predicted_at
                """,  # nosec B608 — 差し込むのは定数の列名だけ
                con,
                params=[horizon, model_name],
            )
            if runs.empty:
                return pd.DataFrame()
            days = pd.to_datetime(runs["predicted_at"].astype(str).map(jst_day), format="%Y%m%d")
            runs["week_start"] = (days - pd.to_timedelta(days.dt.weekday, unit="D")).dt.strftime(
                "%Y-%m-%d"
            )
            keys = ["market", "week_start"] if by_market else ["week_start"]
            weekly = runs.groupby(keys, as_index=False)[["hits", "n"]].sum()
            weekly["hit_rate"] = weekly["hits"] / weekly["n"]
            weekly["n_symbols"] = None
            weekly["n_samples"] = weekly["n"]
            weekly = weekly.sort_values("week_start", ascending=False)
            if by_market:
                weekly = weekly.groupby("market").head(int(n_weeks))
            else:
                weekly = weekly.head(int(n_weeks))
            columns = keys + ["hit_rate", "n_symbols", "n_samples"]
            return weekly[columns].reset_index(drop=True)
        except Exception as e:
            logger.error("週次 Hit Rate 直接集計失敗: %s", e, exc_info=True)
            raise


def _load_weekly_up_rates(
    horizon: int, model_name: str = "production", by_market: bool = False
) -> pd.DataFrame:
    """週ごと（by_market なら市場と週）の予想の上げ率と実際の上げ率を返す（#3389）。

    prediction_accuracy の predicted_ratio・actual_ratio から、直接集計と同じ JST の予想の日で
    週に切って数える。上げの境は direction_match と同じ 0 以上。読み込みの失敗は投げる。

    Returns:
        DataFrame [(market,) week_start, predicted_up_rate, actual_up_rate]。空なら空 DataFrame。
    """
    market_col = "market, " if by_market else ""
    with _db_connection() as con:
        try:
            runs = pd.read_sql(
                f"""
                SELECT
                    {market_col}predicted_at,
                    SUM(CASE WHEN predicted_ratio >= 0 THEN 1 ELSE 0 END) AS pred_up,
                    SUM(CASE WHEN actual_ratio >= 0 THEN 1 ELSE 0 END) AS act_up,
                    COUNT(*) AS n
                FROM prediction_accuracy
                WHERE horizon = %s AND model_name = %s
                  AND predicted_ratio IS NOT NULL AND actual_ratio IS NOT NULL
                GROUP BY {market_col}predicted_at
                """,  # nosec B608 — 差し込むのは定数の列名だけ
                con,
                params=[horizon, model_name],
            )
        except Exception as e:
            logger.error("週次の上げ率の集計失敗: %s", e, exc_info=True)
            raise
    return _weekly_up_rates(runs, by_market=by_market)


def _weekly_up_rates(runs: pd.DataFrame, by_market: bool = False) -> pd.DataFrame:
    """予想の回ごとの上げの数を、JST の予想の日と週で束ねる（#3389・#3539）。

    週の上げ率に加え、週の日の数と、予想の上げ率が UP_RATE_LOW〜UP_RATE_HIGH の外の日の数を
    返す。日は週と同じ JST の予想の日で切る。

    Returns:
        DataFrame [(market,) week_start, predicted_up_rate, actual_up_rate,
        skewed_days, n_days]。空なら空 DataFrame。
    """
    if runs.empty or "predicted_at" not in runs.columns:
        return pd.DataFrame()
    runs = runs.copy()
    days = pd.to_datetime(runs["predicted_at"].astype(str).map(jst_day), format="%Y%m%d")
    runs["day"] = days.dt.strftime("%Y-%m-%d")
    runs["week_start"] = (days - pd.to_timedelta(days.dt.weekday, unit="D")).dt.strftime("%Y-%m-%d")
    keys = ["market", "week_start"] if by_market else ["week_start"]
    daily = runs.groupby(keys + ["day"], as_index=False)[["pred_up", "n"]].sum()
    day_rate = daily["pred_up"] / daily["n"]
    daily["skewed_days"] = ((day_rate < UP_RATE_LOW) | (day_rate > UP_RATE_HIGH)).astype(int)
    daily["n_days"] = 1
    day_counts = daily.groupby(keys, as_index=False)[["skewed_days", "n_days"]].sum()
    weekly = runs.groupby(keys, as_index=False)[["pred_up", "act_up", "n"]].sum()
    weekly["predicted_up_rate"] = weekly["pred_up"] / weekly["n"]
    weekly["actual_up_rate"] = weekly["act_up"] / weekly["n"]
    weekly = weekly.merge(day_counts, on=keys, how="left")
    return weekly[keys + ["predicted_up_rate", "actual_up_rate", "skewed_days", "n_days"]]


def _with_up_rates(weekly: pd.DataFrame, horizon: int, by_market: bool = False) -> pd.DataFrame:
    """週の表に予想の上げ率と実際の上げ率の列を足す（#3389）。数えられない週は欠け。"""
    if weekly.empty or "predicted_up_rate" in weekly.columns:
        return weekly
    if by_market and "market" not in weekly.columns:
        return weekly
    up_rates = _load_weekly_up_rates(horizon, by_market=by_market)
    if up_rates.empty:
        return weekly.assign(predicted_up_rate=None, actual_up_rate=None)
    keys = ["market", "week_start"] if by_market else ["week_start"]
    merged = weekly.astype({"week_start": str}).merge(
        up_rates.astype({"week_start": str}), on=keys, how="left"
    )
    return merged


def _load_weekly_hit_rates(n_weeks: int, horizon: int) -> pd.DataFrame:
    """週次 Hit Rate を返す。スナップショット優先、不足時は直接集計。

    どちらの道でも、予想の上げ率と実際の上げ率は prediction_accuracy から足す（#3389）。

    Args:
        n_weeks: 取得する週数
        horizon: 対象ホライズン（直接集計フォールバック用）

    Returns:
        DataFrame [week_start, hit_rate, ..., predicted_up_rate, actual_up_rate]
        (week_start 降順)
    """
    weekly = _load_weekly_hit_rates_from_snapshots(n_weeks)
    if len(weekly) >= 2:
        return _with_up_rates(weekly, horizon)

    logger.info(
        "accuracy_weekly_snapshots データ不足 (%d 週) — prediction_accuracy を直接集計します",
        len(weekly),
    )
    return _with_up_rates(_load_weekly_hit_rates_direct(n_weeks, horizon), horizon)


def _load_weekly_hit_rates_by_market(n_weeks: int, horizon: int) -> pd.DataFrame:
    """市場ごとの週次 Hit Rate を返す（#2673）。

    道の選び方は _load_weekly_hit_rates と同じ（スナップショットの週が2週以上なら
    スナップショット、足りなければ直接集計）。スナップショットに market の列が無ければ、
    直接集計へ移らず空の表を返す（全体と別の道の値を並べない）。

    Returns:
        DataFrame [market, week_start, hit_rate, ...] (week_start 降順)。空なら空 DataFrame。
    """
    snap = load_weekly_accuracy_snapshots(n_weeks=n_weeks, raise_on_error=True)
    if len(_weekly_from_snapshots(snap)) >= 2:
        weekly = _weekly_from_snapshots(snap, by_market=True)
    else:
        weekly = _load_weekly_hit_rates_direct(n_weeks, horizon, by_market=True)
    return _with_up_rates(weekly, horizon, by_market=True)


def _compare_weeks(
    weekly: pd.DataFrame, weeks: int
) -> Optional[tuple[str, float, float, float, int, str]]:
    """当週と過去 weeks 週の平均を比べる。2週に満たなければ None。

    平均に実際に入った週の数と最も古い週も返す。表が weeks + 1 行より短いと
    weeks より少なく、保存の欠けた週を飛ばすと暦の上で weeks 週より前に広がる（#3031）。

    Returns:
        (current_week, current_hit_rate, avg_hit_rate, drop_ratio,
         avg_weeks_used, avg_oldest_week)
    """
    if weekly.empty or len(weekly) < 2:
        return None
    weekly = weekly.sort_values("week_start", ascending=False).reset_index(drop=True)
    current_week = str(weekly.iloc[0]["week_start"])
    current_hit_rate = float(weekly.iloc[0]["hit_rate"])
    past = weekly.iloc[1 : weeks + 1]
    avg_hit_rate = float(past["hit_rate"].mean())
    if avg_hit_rate > 0:
        drop_ratio = (avg_hit_rate - current_hit_rate) / avg_hit_rate
    else:
        drop_ratio = 0.0
    avg_oldest_week = str(past.iloc[-1]["week_start"])
    return current_week, current_hit_rate, avg_hit_rate, drop_ratio, len(past), avg_oldest_week


class _OneSided(NamedTuple):
    """当週の上げ率と、予想の向きの片寄りで判定しない印（#3389）。"""

    current_predicted_up_rate: Optional[float]
    current_actual_up_rate: Optional[float]
    skip_reason: Optional[str]
    skewed_weeks: list[str]


def _rate_or_none(row: pd.Series, column: str) -> Optional[float]:
    value = row.get(column)
    if value is None or pd.isna(value):
        return None
    return float(value)


def _mostly_skewed_days(row: pd.Series) -> bool:
    """予想の上げ率が線の外の日が、週の日の半分以上か（#3539）。数えられなければ偽。"""
    skewed_days = _rate_or_none(row, "skewed_days")
    n_days = _rate_or_none(row, "n_days")
    if skewed_days is None or n_days is None or n_days <= 0:
        return False
    return skewed_days * 2 >= n_days


def _one_sided(weekly: pd.DataFrame, weeks: int) -> _OneSided:
    """当週と平均に入った週のうち、予想の上げ率が UP_RATE_LOW〜UP_RATE_HIGH の外の週を拾う。

    予想がほぼ一方の向きの週は、向きの的中率がその週の相場の上げの割合（か 1 からそれを
    引いた値）とほぼ同じになり、モデルの腕でなく相場の向きで動く。そうした週を当週か平均に
    含むときは判定しない（#3389。shadow_evaluation と昇格の見張りと同じ見方）。
    週の値が線の内でも、予想の日ごとの上げ率が線の外の日が週の日の半分以上ある週は
    片寄りに数える（#3539。向きの違う日が混ざると週の値は線の内に入るため）。
    上げ率を数えられない週（欠け）は片寄りに数えない。
    """
    weekly = weekly.sort_values("week_start", ascending=False).reset_index(drop=True)
    used = weekly.iloc[: weeks + 1]
    skewed = []
    for _, row in used.iterrows():
        rate = _rate_or_none(row, "predicted_up_rate")
        if rate is not None and (rate < UP_RATE_LOW or rate > UP_RATE_HIGH):
            skewed.append(str(row["week_start"]))
        elif _mostly_skewed_days(row):
            skewed.append(str(row["week_start"]))
    current = weekly.iloc[0]
    return _OneSided(
        current_predicted_up_rate=_rate_or_none(current, "predicted_up_rate"),
        current_actual_up_rate=_rate_or_none(current, "actual_up_rate"),
        skip_reason=SKIP_REASON_ONE_SIDED if skewed else None,
        skewed_weeks=skewed,
    )


def one_sided_week_starts(horizon: int = 1, model_name: str = "production") -> list[str]:
    """予想の向きの片寄りの週の week_start を返す（#3647。週報の連続低下の警告に使う）。

    月報のドリフト検知と同じ物差し（_load_weekly_up_rates の上げ率と _one_sided の判定）で
    数える。読み込みの失敗は投げる。
    """
    up_rates = _load_weekly_up_rates(horizon, model_name=model_name)
    if up_rates.empty:
        return []
    return _one_sided(up_rates, len(up_rates)).skewed_weeks


def _market_drifts(
    by_market: pd.DataFrame, weeks: int, threshold: float
) -> list[MarketDriftResult]:
    """市場ごとの検知結果を jp・us の順（ほかの市場は後ろ）で返す（#2673）。"""
    markets = list(_MARKETS)
    if not by_market.empty and "market" in by_market.columns:
        markets += sorted(set(by_market["market"].astype(str)) - set(_MARKETS))
    results = []
    for market in markets:
        if by_market.empty or "market" not in by_market.columns:
            compared = None
        else:
            market_weekly = by_market[by_market["market"] == market]
            compared = _compare_weeks(market_weekly, weeks)
        if compared is None:
            results.append(MarketDriftResult(market=market))
            continue
        current_week, current_hit_rate, avg_hit_rate, drop_ratio, used, oldest = compared
        one_sided = _one_sided(market_weekly, weeks)
        results.append(
            MarketDriftResult(
                market=market,
                current_week=current_week,
                current_hit_rate=current_hit_rate,
                avg_hit_rate=avg_hit_rate,
                drop_ratio=drop_ratio,
                is_drifted=drop_ratio >= threshold and one_sided.skip_reason is None,
                avg_weeks_used=used,
                avg_oldest_week=oldest,
                current_predicted_up_rate=one_sided.current_predicted_up_rate,
                current_actual_up_rate=one_sided.current_actual_up_rate,
                skip_reason=one_sided.skip_reason,
                skewed_weeks=one_sided.skewed_weeks,
            )
        )
        logger.info(
            "週次 Hit Rate ドリフト検査 (%s): week=%s current=%.3f avg=%.3f drop=%.2f%% drifted=%s",
            market,
            current_week,
            current_hit_rate,
            avg_hit_rate,
            drop_ratio * 100,
            results[-1].is_drifted,
        )
    return results


def check_weekly_hit_rate_drift(
    weeks: int = 4,
    threshold: float = 0.05,
    horizon: int = 1,
) -> DriftMonitorResult:
    """週次 Hit Rate トレンドを監視し、モデルドリフトを検知する。

    過去 weeks 週の平均 Hit Rate と当週の Hit Rate を比較し、
    (avg - current) / avg >= threshold の場合に is_drifted=True を返す。

    Args:
        weeks: 比較対象の週数（デフォルト 4）
        threshold: ドリフト判定の低下率閾値（デフォルト 0.05 = 5%）
        horizon: 対象ホライズン（デフォルト 1）

    Returns:
        DriftMonitorResult

    Raises:
        Exception: スナップショットか直接集計の読み込みが落ちたとき。データ不足の結果に
            倒さず、月報の検査失敗として扱わせる（#2427）
    """
    checked_at = datetime.now().isoformat()

    weekly = _load_weekly_hit_rates(n_weeks=weeks + 1, horizon=horizon)
    if not weekly.empty:
        weekly = weekly.sort_values("week_start", ascending=False).reset_index(drop=True)
    compared = _compare_weeks(weekly, weeks)

    if compared is None:
        logger.warning("週次 Hit Rate データ不足: %d 週分 (最低 2 週必要)", len(weekly))
        return DriftMonitorResult(
            checked_at=checked_at,
            current_week=None,
            current_hit_rate=None,
            avg_hit_rate=None,
            drop_ratio=None,
            is_drifted=False,
            alert_weeks=weeks,
            alert_threshold=threshold,
        )

    current_week, current_hit_rate, avg_hit_rate, drop_ratio, used, oldest = compared

    one_sided = _one_sided(weekly, weeks)
    is_drifted = drop_ratio >= threshold and one_sided.skip_reason is None

    logger.info(
        "週次 Hit Rate ドリフト検査: week=%s current=%.3f avg=%.3f drop=%.2f%% drifted=%s "
        "skip=%s skewed=%s",
        current_week,
        current_hit_rate,
        avg_hit_rate,
        drop_ratio * 100,
        is_drifted,
        one_sided.skip_reason,
        one_sided.skewed_weeks,
    )

    return DriftMonitorResult(
        checked_at=checked_at,
        current_week=current_week,
        current_hit_rate=current_hit_rate,
        avg_hit_rate=avg_hit_rate,
        drop_ratio=drop_ratio,
        is_drifted=is_drifted,
        alert_weeks=weeks,
        alert_threshold=threshold,
        current_symbols=_count_or_none(weekly.iloc[0], "n_symbols"),
        current_samples=_count_or_none(weekly.iloc[0], "n_samples"),
        by_market=_market_drifts(
            _load_weekly_hit_rates_by_market(n_weeks=weeks + 1, horizon=horizon),
            weeks,
            threshold,
        ),
        avg_weeks_used=used,
        avg_oldest_week=oldest,
        current_predicted_up_rate=one_sided.current_predicted_up_rate,
        current_actual_up_rate=one_sided.current_actual_up_rate,
        skip_reason=one_sided.skip_reason,
        skewed_weeks=one_sided.skewed_weeks,
    )


def _count_or_none(row: pd.Series, column: str) -> Optional[int]:
    """週の行の件数の列を int で返す。列が無いか欠けなら None（#2506）。"""
    value = row.get(column)
    if value is None or pd.isna(value):
        return None
    return int(value)
