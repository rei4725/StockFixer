"""Discord API 層向けの問い合わせサービス。"""

from __future__ import annotations

import csv
import json
import os
import re
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from src.domain.ports import AnalyticsQuery, PredictionResultRepository
from src.domain.types import PredictionResult, ShapFeatureContribution, SignalSnapshot
from src.reporting.ports import ExplainShapFn, PredictSingleFn
from src.reporting.types import (
    MarketPredictionSnapshot,
    MonthlyReportSummary,
    WatchlistPredictionRow,
    WatchlistPredictionView,
)
from src.utils.data_path_utils import get_monitor_list_path, get_results_dir
from src.utils.logger import get_logger
from src.utils.scheduler_types import SchedulerJobStatus

logger = get_logger(__name__)

_predict_single_fn: PredictSingleFn | None = None
_explain_shap_fn: ExplainShapFn | None = None


def register_prediction_fns(
    predict_fn: PredictSingleFn,
    explain_fn: ExplainShapFn,
) -> None:
    """予測関数を登録する（orchestration 起動時に1回だけ呼ぶ）。"""
    global _predict_single_fn, _explain_shap_fn
    _predict_single_fn = predict_fn
    _explain_shap_fn = explain_fn


def _to_prediction_results(df: pd.DataFrame | None) -> list[PredictionResult]:
    if df is None or df.empty:
        return []
    return [PredictionResult.from_dataframe_row(row) for _, row in df.iterrows()]


def get_ranked_prediction_results(
    market: str,
    rank_type: str,
    predicted_at: str | None = None,
    *,
    predictions: PredictionResultRepository,
) -> list[PredictionResult]:
    if rank_type == "top10":
        df = predictions.results_at(predicted_at=predicted_at, market=market, top_n=10)
    elif rank_type == "worst10":
        df = predictions.results_at(predicted_at=predicted_at, market=market, worst_n=10)
    else:
        df = predictions.results_at(predicted_at=predicted_at, market=market)
    return _to_prediction_results(df)


def _run_date(predicted_at: str) -> date | None:
    """予想の回の時刻（20261021_073000 か ISO 形式）から日付を読む。読めなければ None。"""
    try:
        return datetime.strptime(predicted_at[:15], "%Y%m%d_%H%M%S").date()
    except ValueError:
        pass
    try:
        return pd.Timestamp(predicted_at).date()
    except (ValueError, TypeError):
        return None


def _previous_weekday(today: date) -> date:
    """today の前の営業日（土日だけを飛ばす。祝日は数え分けない）。"""
    previous = today - timedelta(days=1)
    while previous.weekday() >= 5:
        previous -= timedelta(days=1)
    return previous


def get_latest_market_prediction_snapshots(
    *,
    predictions: PredictionResultRepository,
    today: date | None = None,
) -> tuple[str | None, list[MarketPredictionSnapshot]]:
    # production の後に保存される challenger の回を掴まないよう、版を絞る
    latest_ts = predictions.latest_timestamp(model_version="production")
    if not latest_ts:
        return None, []

    run_date = _run_date(latest_ts)
    if today is None:
        today = datetime.now(ZoneInfo("Asia/Tokyo")).date()
    if run_date is not None and run_date < _previous_weekday(today):
        logger.warning(
            "通知に使う production の予想の回 %s が前の営業日 %s より古い",
            latest_ts,
            _previous_weekday(today).isoformat(),
        )

    snapshots: list[MarketPredictionSnapshot] = []
    for market in sorted(predictions.markets_at(latest_ts) or []):
        snapshots.append(
            MarketPredictionSnapshot(
                market=market,
                top_results=get_ranked_prediction_results(
                    market, "top10", latest_ts, predictions=predictions
                ),
                worst_results=get_ranked_prediction_results(
                    market, "worst10", latest_ts, predictions=predictions
                ),
            )
        )
    return latest_ts, snapshots


def get_watchlist_prediction_view() -> WatchlistPredictionView:
    if _predict_single_fn is None:
        raise RuntimeError(
            "predict_single_fn が未登録です。register_prediction_fns() を先に呼び出してください。"
        )
    watchlist_path = get_monitor_list_path()
    rows: list[WatchlistPredictionRow] = []
    try:
        with open(watchlist_path, encoding="utf-8") as file_handle:
            reader = csv.reader(file_handle)
            for row in reader:
                if len(row) < 2:
                    continue
                market, symbol = row[0], row[1]
                result = _predict_single_fn(market, symbol)
                if result is None:
                    rows.append(
                        WatchlistPredictionRow(
                            symbol=symbol,
                            current_price=None,
                            avg_pred_price=None,
                            diff_ratio=None,
                        )
                    )
                    continue
                try:
                    diff_ratio = (
                        result.avg_pred_price - result.current_price
                    ) / result.current_price
                except (TypeError, ZeroDivisionError):
                    diff_ratio = None
                rows.append(
                    WatchlistPredictionRow(
                        symbol=str(result.symbol),
                        current_price=float(result.current_price),
                        avg_pred_price=float(result.avg_pred_price),
                        diff_ratio=diff_ratio,
                    )
                )
    except Exception as exc:
        logger.error("監視対象予測処理で例外発生", exc_info=True)
        return WatchlistPredictionView(error_message=f"[エラー] 監視対象予測処理で例外: {exc}")

    return WatchlistPredictionView(rows=rows)


def get_signal_snapshot(market: str, symbol: str, explain: bool = False) -> SignalSnapshot | None:
    if _predict_single_fn is None or _explain_shap_fn is None:
        raise RuntimeError(
            "prediction fns が未登録です。register_prediction_fns() を先に呼び出してください。"
        )

    result = _predict_single_fn(market, symbol)
    if result is None:
        return None

    if not explain:
        return SignalSnapshot(prediction=result)

    shap_result = _explain_shap_fn(market, symbol, 5)
    if not shap_result:
        return SignalSnapshot(prediction=result)

    features = [
        ShapFeatureContribution(feature=item["feature"], shap_value=float(item["shap_value"]))
        for item in shap_result.get("top_features", [])
    ]
    return SignalSnapshot(
        prediction=result,
        shap_direction=shap_result.get("direction"),
        top_features=features,
    )


def get_scheduler_job_statuses(state_file_path: str | None = None) -> list[SchedulerJobStatus]:
    state_path = state_file_path or os.path.join(get_results_dir(), "scheduler_queue_state.json")
    with open(state_path, encoding="utf-8") as file_handle:
        state = json.load(file_handle)

    events = state.get("events", [])
    last_runs: dict[str, str] = {}
    last_status: dict[str, str] = {}
    for event in reversed(events):
        job_id = event.get("job_id", "")
        if job_id and job_id not in last_runs:
            last_runs[job_id] = event.get("finished_at") or event.get("started_at")
            last_status[job_id] = event.get("status", "不明")

    job_labels = {
        "daily_pipeline": "日次 (daily_pipeline)",
        "weekly_model_training": "週次 (weekly_model_training)",
    }
    return [
        SchedulerJobStatus(
            job_id=job_id,
            label=label,
            last_run_at=last_runs.get(job_id),
            status=last_status.get(job_id, "-"),
        )
        for job_id, label in job_labels.items()
    ]


class MonthlyReportMonthError(ValueError):
    """月次KPIで、出せない月を指定されたことを表す。"""


_MONTH_PATTERN = re.compile(r"\d{4}-(0[1-9]|1[0-2])")


def _current_month() -> str:
    """今の月（run_monthly_report の省略時と同じ datetime.now() の月）を YYYY-MM で返す。"""
    return datetime.now().strftime("%Y-%m")


def _check_target_month(target_month: str | None) -> None:
    """指定の月が、今の窓の数字で答えられる月かを確かめる。だめなら例外を投げる。"""
    if target_month is None:
        return
    if not _MONTH_PATTERN.fullmatch(target_month):
        raise MonthlyReportMonthError(
            f"月は YYYY-MM の形で指定してください（受け取った値: {target_month!r}）"
        )
    current = _current_month()
    if target_month != current:
        raise MonthlyReportMonthError(
            f"月次KPIは今の窓の数字しか出せないため、今の月（{current}）だけを指定できます"
            f"（指定: {target_month}）"
        )


def check_target_month(target_month: str | None) -> None:
    """月次KPIの対象の月を確かめる公開の入口（CLI の --month 向け、#3248）。

    決まりは get_monthly_report_summary と同じ。省略か今の月だけを通し、
    それ以外は MonthlyReportMonthError を投げる。
    """
    _check_target_month(target_month)


def get_monthly_report_summary(
    target_month: str | None = None,
    *,
    analytics: AnalyticsQuery,
) -> MonthlyReportSummary:
    """月次KPIサマリーを取得する。Discord /monthlyreport コマンド向け。

    数字は今の窓（最新の WF と今日から30日）からしか出せないため、
    target_month は省略か今の月だけを受け付ける。それ以外は数字を計算せず
    MonthlyReportMonthError（ValueError）を投げる。
    """
    _check_target_month(target_month)
    from src.reporting.monthly import run_monthly_report

    return run_monthly_report(target_month=target_month, analytics=analytics)
