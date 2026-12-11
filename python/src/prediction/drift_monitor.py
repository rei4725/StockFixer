"""
週次 Hit Rate トレンド監視・モデルドリフト検知（R-274）

prediction_accuracy テーブルの Hit Rate を週次集計し、
過去 N 週平均から閾値以上低下したらドリフトとして検知する。

設定: config/settings.py の DRIFT_ALERT_WEEKS / DRIFT_ALERT_THRESHOLD
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

import pandas as pd

from src.prediction.db import jst_day, load_weekly_accuracy_snapshots
from src.prediction.types import DriftMonitorResult, MarketDriftResult  # noqa: F401
from src.utils.db._connection import _db_connection
from src.utils.logger import get_logger

logger = get_logger(__name__)

# 月報に市場ごとの行を必ず出す市場（データ不足でも N/A の行を出す。#2673）
_MARKETS = ("jp", "us")


def _load_weekly_hit_rates_from_snapshots(n_weeks: int) -> pd.DataFrame:
    """accuracy_weekly_snapshots から週次 Hit Rate を取得する。

    読み込みの失敗はデータ不足に倒さず投げる（月報の検査失敗に届ける。#2427）。

    hit_rate は銘柄ごとの direction_accuracy の平均。n_symbols は週の行数、
    n_samples は週の n_samples の合計（列が無ければ欠け）で、見える化だけに使う（#2506）。

    Returns:
        DataFrame [week_start, hit_rate, n_symbols, n_samples] (week_start 降順)。
        空の場合は空 DataFrame。
    """
    snap = load_weekly_accuracy_snapshots(n_weeks=n_weeks, raise_on_error=True)
    return _weekly_from_snapshots(snap)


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
    weekly = grouped["direction_accuracy"].mean().rename("hit_rate").to_frame()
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


def _load_weekly_hit_rates(n_weeks: int, horizon: int) -> pd.DataFrame:
    """週次 Hit Rate を返す。スナップショット優先、不足時は直接集計。

    Args:
        n_weeks: 取得する週数
        horizon: 対象ホライズン（直接集計フォールバック用）

    Returns:
        DataFrame [week_start, hit_rate] (week_start 降順)
    """
    weekly = _load_weekly_hit_rates_from_snapshots(n_weeks)
    if len(weekly) >= 2:
        return weekly

    logger.info(
        "accuracy_weekly_snapshots データ不足 (%d 週) — prediction_accuracy を直接集計します",
        len(weekly),
    )
    return _load_weekly_hit_rates_direct(n_weeks, horizon)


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
        return _weekly_from_snapshots(snap, by_market=True)
    return _load_weekly_hit_rates_direct(n_weeks, horizon, by_market=True)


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
            compared = _compare_weeks(by_market[by_market["market"] == market], weeks)
        if compared is None:
            results.append(MarketDriftResult(market=market))
            continue
        current_week, current_hit_rate, avg_hit_rate, drop_ratio, used, oldest = compared
        results.append(
            MarketDriftResult(
                market=market,
                current_week=current_week,
                current_hit_rate=current_hit_rate,
                avg_hit_rate=avg_hit_rate,
                drop_ratio=drop_ratio,
                is_drifted=drop_ratio >= threshold,
                avg_weeks_used=used,
                avg_oldest_week=oldest,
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

    is_drifted = drop_ratio >= threshold

    logger.info(
        "週次 Hit Rate ドリフト検査: week=%s current=%.3f avg=%.3f drop=%.2f%% drifted=%s",
        current_week,
        current_hit_rate,
        avg_hit_rate,
        drop_ratio * 100,
        is_drifted,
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
    )


def _count_or_none(row: pd.Series, column: str) -> Optional[int]:
    """週の行の件数の列を int で返す。列が無いか欠けなら None（#2506）。"""
    value = row.get(column)
    if value is None or pd.isna(value):
        return None
    return int(value)
