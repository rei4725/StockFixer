"""
reporting BC の月次 KPI 集約サービス。

データは入口（monthly.py）が AnalyticsQuery から取得して渡す。本モジュールは
DB を読まず、受け取ったデータを集約するだけの内側の関数群である。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

import pandas as pd

from src.reporting.drift_thresholds import (
    DRIFT_STALE_DAYS,
    DriftSelection,
    DriftThresholds,
    select_drifted_symbols,
)
from src.reporting.types import DriftBreakdown, DriftMarketCount, DriftNotEvaluatedMonth
from src.utils.logger import get_logger

logger = get_logger(__name__)

_REPORT_DAYS = 30

# 判定した銘柄が0の月の理由（#3420）。語は日次のドリフト検査の not_evaluated にそろえる
NO_ROWS = "no_rows"
NO_CURRENT_SYMBOLS = "no_current_symbols"
BELOW_MIN_SAMPLES = "below_min_samples"
_JST_OFFSET = timedelta(hours=9)

_EMPTY_DIFF: dict = {
    "tracked_count": 0,
    "paper_filled_count": 0,
    "comparable_count": 0,
    "avg_paper_slippage": 0.0,
    "avg_real_slippage": 0.0,
    "avg_abs_price_diff": 0.0,
    "avg_abs_diff_ratio": 0.0,
    "max_abs_price_diff": 0.0,
}


@dataclass
class MonthlyKPI:
    """月次レポート用 KPI 集約結果。"""

    hit_rate: Optional[float]
    avg_slippage: Optional[float]
    drift_count: int
    diff_summary: dict = field(default_factory=dict)
    # 判定した銘柄数・実効の線・市場ごとの内訳（#2688）。None なら月報は閾値超過銘柄数の1行だけ
    drift_breakdown: Optional[DriftBreakdown] = None
    # 判定した銘柄が0の月の理由（#3420）。1銘柄以上を判定した月は None
    drift_not_evaluated: Optional[DriftNotEvaluatedMonth] = None


def get_monthly_kpis(
    days: int = _REPORT_DAYS,
    *,
    diff_summary: Optional[dict],
    accuracy_df: pd.DataFrame,
    drift_df: pd.DataFrame,
    drift_thresholds: Optional[DriftThresholds] = None,
) -> MonthlyKPI:
    """hit_rate / avg_slippage / drift_count を集約して返す。

    入力はすべて入口が AnalyticsQuery から取得して渡す（自分では読みに行かない）。
    accuracy_df は窓の中の採点をすべて含む prediction_accuracy(horizon=1) の戻り値
    （model_name 列があれば production の行だけで、predicted_at 列があればその JST の日付が
    窓の中の行だけで hit_rate を出す）、
    drift_df は drift_summary(horizon=1, recent_n=30) の戻り値（銘柄ごとの直近30件の採点。
    日数の窓ではない）を想定する。ドリフトの数えでは、最後の予想が DRIFT_STALE_DAYS（10日）
    より古い銘柄を、日次のドリフト検査・週次の警告・ダッシュボードと同じ線で外す（#3870）。
    days は Hit Rate の窓の日数で、ドリフトの数えには使わない。
    drift_thresholds は入口が読んだドリフト判定の設定値（省略時は既定値）。

    diff_summary の取得に失敗した場合は None を渡すこと。None のときは avg_slippage を
    「計測されたゼロ」(0.0) ではなく「データなし」(None) として扱い、
    diff_summary フィールドには表示用の _EMPTY_DIFF を補う。
    tracked_count が 0 のときと、約定したペーパーの行（paper_filled_count）が 0 のときも、
    アダプタが補った 0.0 を計測値とせず None にする（#1334）。
    """
    if diff_summary is None:
        avg_slippage = None
        resolved_diff_summary = dict(_EMPTY_DIFF)
    elif diff_summary.get("tracked_count") == 0 or diff_summary.get("paper_filled_count") == 0:
        avg_slippage = None
        resolved_diff_summary = diff_summary
    else:
        raw_avg_slippage = diff_summary.get("avg_paper_slippage")
        avg_slippage = float(raw_avg_slippage) if raw_avg_slippage is not None else None
        resolved_diff_summary = diff_summary
    return MonthlyKPI(
        hit_rate=_compute_hit_rate(accuracy_df, days),
        avg_slippage=avg_slippage,
        drift_count=_compute_drift_count(drift_df, drift_thresholds),
        diff_summary=resolved_diff_summary,
        drift_breakdown=_compute_drift_breakdown(drift_df, drift_thresholds),
        drift_not_evaluated=_compute_drift_not_evaluated(drift_df, drift_thresholds),
    )


def _compute_hit_rate(accuracy_df: pd.DataFrame, days: int = _REPORT_DAYS) -> Optional[float]:
    # 呼び出し元の DataFrame を書き換えないようコピーしてから列を変換する
    df = accuracy_df.copy()
    if df.empty or "direction_match" not in df.columns:
        return None
    # challenger の影の予想の採点を本番の的中率に混ぜない（#1090）
    if "model_name" in df.columns:
        df = df[df["model_name"] == "production"]
    if "predicted_at" in df.columns:
        # checked_at は採点し直しのたびに今に書き換わり、古い予想も窓に入るため使わない（#1725）
        df = df[predicted_jst_date(df["predicted_at"]) >= window_start_jst(days)]
    elif "checked_at" in df.columns:
        df["checked_at"] = pd.to_datetime(df["checked_at"], errors="coerce")
        cutoff = datetime.now() - timedelta(days=days)
        df = df[df["checked_at"] >= cutoff]
    if df.empty:
        return None
    return float(df["direction_match"].astype(float).mean())


def predicted_jst_date(predicted_at: pd.Series) -> pd.Series:
    """predicted_at（UTC の 'YYYYMMDD_HHMMSS'）を JST の日付（0時の Timestamp）にする。

    週の記録（prediction.db.accuracy.jst_day、#1229）と同じく、UTC に9時間を足した日付で
    切る。時刻が読めない行は NaT になり、窓との比べでは窓の外に倒れる。
    """
    digits = predicted_at.astype(str).str.replace(r"[^0-9]", "", regex=True)
    utc = pd.to_datetime(digits.str[:14], format="%Y%m%d%H%M%S", errors="coerce")
    return (utc + _JST_OFFSET).dt.normalize()


def window_start_jst(days: int = _REPORT_DAYS) -> pd.Timestamp:
    """月次の窓の初日（JST の今日から days 日前の 0時）を返す。"""
    jst_now = datetime.now(timezone.utc).replace(tzinfo=None) + _JST_OFFSET
    return pd.Timestamp(jst_now.date()) - pd.Timedelta(days=days)


def _compute_drift_count(
    drift_df: pd.DataFrame,
    thresholds: Optional[DriftThresholds] = None,
    stale_days: int = DRIFT_STALE_DAYS,
) -> int:
    """日次のドリフト検査と同じ判定（サンプル数の下限・中央値に合わせた線）で数える（#1089）。

    drift_df は銘柄ごとの直近の件数の採点（月報は30件）で、日数の窓ではない。
    最後の予想（last_predicted_at、UTC の 'YYYYMMDD_HHMMSS'）が stale_days 日
    （既定は日次の検査と同じ DRIFT_STALE_DAYS、#3870）より古い銘柄は、もう予想していない
    銘柄として判定と中央値から外す（#1335）。列が無い表と時刻が読めない行は、今までどおり数える。
    """
    selected = _select_in_window(drift_df, thresholds, stale_days)
    return 0 if selected is None else len(selected[0].triggered)


def _select_in_window(
    drift_df: pd.DataFrame,
    thresholds: Optional[DriftThresholds],
    stale_days: int,
) -> Optional[tuple[DriftSelection, pd.DataFrame]]:
    """最後の予想が stale_days 日以内の銘柄で判定し、(判定の結果, 判定した銘柄の表) を返す。

    表が空なら None。
    """
    if drift_df is None or drift_df.empty:
        return None
    cutoff = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=stale_days)
    df = drop_stale_symbols(drift_df, cutoff)
    if df.empty:
        return None
    resolved = thresholds or DriftThresholds()
    selection = select_drifted_symbols(df, resolved)
    return selection, df[df["n_samples"] >= resolved.min_samples]


def _compute_drift_breakdown(
    drift_df: pd.DataFrame,
    thresholds: Optional[DriftThresholds] = None,
    stale_days: int = DRIFT_STALE_DAYS,
) -> Optional[DriftBreakdown]:
    """_compute_drift_count と同じ古さの線と判定で、判定した銘柄数・実効の線・市場ごとの内訳を返す。

    #2688。表が空なら None。market の列が無い表では by_market を空にする。
    """
    selected = _select_in_window(drift_df, thresholds, stale_days)
    if selected is None:
        return None
    selection, eligible = selected
    by_market: list[DriftMarketCount] = []
    if "market" in eligible.columns:
        triggered_counts = selection.triggered["market"].value_counts()
        for market, evaluated in eligible["market"].value_counts().sort_index().items():
            by_market.append(
                DriftMarketCount(
                    market=str(market),
                    evaluated=int(evaluated),
                    triggered=int(triggered_counts.get(market, 0)),
                )
            )
    return DriftBreakdown(
        n_evaluated=selection.n_evaluated,
        mae_threshold=selection.mae_threshold,
        hit_rate_threshold=selection.hit_rate_threshold,
        min_samples=(thresholds or DriftThresholds()).min_samples,
        by_market=by_market,
    )


def _compute_drift_not_evaluated(
    drift_df: pd.DataFrame,
    thresholds: Optional[DriftThresholds] = None,
    stale_days: int = DRIFT_STALE_DAYS,
) -> Optional[DriftNotEvaluatedMonth]:
    """_compute_drift_count と同じ古さの線で判定した銘柄が0なら、その理由と数を返す（#3420）。

    採点の行が無い・最後の予想が古い銘柄を外すと何も残らない・全銘柄が最小サンプル数に
    届かない、のどれかなら理由を返し、1銘柄以上を判定したなら None を返す。
    """
    min_samples = (thresholds or DriftThresholds()).min_samples
    if drift_df is None or drift_df.empty:
        return DriftNotEvaluatedMonth(NO_ROWS, 0, min_samples)
    cutoff = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=stale_days)
    df = drop_stale_symbols(drift_df, cutoff)
    if df.empty:
        return DriftNotEvaluatedMonth(NO_CURRENT_SYMBOLS, 0, min_samples)
    selected = _select_in_window(drift_df, thresholds, stale_days)
    if selected is not None and selected[0].n_evaluated > 0:
        return None
    return DriftNotEvaluatedMonth(BELOW_MIN_SAMPLES, len(df), min_samples)


def drop_stale_symbols(drift_df: pd.DataFrame, cutoff_utc: datetime) -> pd.DataFrame:
    """最後の予想（last_predicted_at、UTC の 'YYYYMMDD_HHMMSS'）が cutoff_utc より古い銘柄を外す。

    cutoff_utc は tz を持たない UTC の時刻。月次の閾値超過銘柄数（#1335、線は #3870 から
    DRIFT_STALE_DAYS）と週次レポート（#1350）で同じ物差しにする。列が無い表と時刻が読めない行は、今までどおり残す。
    """
    if drift_df is None or drift_df.empty or "last_predicted_at" not in drift_df.columns:
        return drift_df
    digits = drift_df["last_predicted_at"].astype(str).str.replace(r"[^0-9]", "", regex=True)
    last_at = pd.to_datetime(digits.str[:14], format="%Y%m%d%H%M%S", errors="coerce")
    return drift_df[last_at.isna() | (last_at >= cutoff_utc)]
