"""
月次KPIレポートパイプライン（R-203）

最重要KPI（Net Return / Max Drawdown / Sharpe Ratio）と補助KPI
（Hit Rate / Avg Slippage）を集計し MonthlyReportSummary を返す。

データソース:
    - Net Return / Sharpe / Max Drawdown : 最新の Walk-Forward レポート CSV
    - Hit Rate / Avg Slippage / Drift    : AnalyticsQuery から取得し kpi.py で集約
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

import pandas as pd

from src.domain.ports import AnalyticsQuery
from src.reporting.drift_thresholds import load_drift_thresholds
from src.reporting.kpi import (
    _REPORT_DAYS,
    MonthlyKPI,
    get_monthly_kpis,
    predicted_jst_date,
    window_start_jst,
)
from src.reporting.monthly_accuracy_skips import accuracy_skip_lines
from src.reporting.monthly_allocation import AllocationEquityLoader, allocation_lines
from src.reporting.monthly_backtest_promotion import backtest_promotion_lines
from src.reporting.monthly_data_fetch import data_fetch_lines
from src.reporting.monthly_direction import direction_lines
from src.reporting.monthly_drift import drift_section_lines
from src.reporting.monthly_format import _f2, _pct
from src.reporting.monthly_horizon_exit import horizon_exit_lines
from src.reporting.monthly_index_strategies import index_strategies_lines
from src.reporting.monthly_market_baseline import BaselineFn, market_baseline_lines
from src.reporting.monthly_ops_alerts import ops_alerts_lines
from src.reporting.monthly_optimize_runs import optimize_run_lines
from src.reporting.monthly_order_gate import order_gate_lines
from src.reporting.monthly_paper_roundtrips import (
    OrdersLoader,
    SplitLoaderFactory,
    paper_roundtrip_lines,
)
from src.reporting.monthly_paper_weeks import paper_weeks_lines
from src.reporting.monthly_pre_close import pre_close_lines
from src.reporting.monthly_prediction_coverage import prediction_coverage_lines
from src.reporting.monthly_regime_leverage import RegimeLeverageRowsLoader, regime_leverage_lines
from src.reporting.monthly_rule_accuracy import rule_accuracy_lines
from src.reporting.monthly_settle import settle_lines
from src.reporting.monthly_shadow_weeks import shadow_weeks_lines
from src.reporting.monthly_unified_training import unified_training_lines
from src.reporting.monthly_wf_market import wf_market_lines
from src.reporting.types import MonthlyReportSummary, WfMarketKPI
from src.utils.data_path_utils import get_results_dir
from src.utils.logger import get_logger
from src.utils.wf_summary import load_latest_wf_summary

logger = get_logger(__name__)

# 予測精度を1回に読む行数。窓の中の行がこれを超えるときは倍にして読み直す
_ACCURACY_PAGE_ROWS = 5000


# ---------------------------------------------------------------------------
# 内部ヘルパー
# ---------------------------------------------------------------------------


def _load_latest_wf_summary() -> tuple[Optional[pd.DataFrame], Optional[str]]:
    """最新の Walk-Forward サマリー CSV を返す。(DataFrame, ファイル名)"""
    return load_latest_wf_summary(Path(get_results_dir()) / "backtest" / "walk_forward_reports")


def _mean_metric(df: pd.DataFrame, col: str) -> Optional[float]:
    if col not in df.columns:
        return None
    val = pd.to_numeric(df[col], errors="coerce").mean()
    return float(val) if not pd.isna(val) else None


def _count_success_symbols(df: pd.DataFrame) -> Optional[int]:
    """total_return の入った行の銘柄数（market・symbol の重なりを除く）を返す。

    WF サマリーは失敗した銘柄を error だけの行として書き、記録の保存だけが
    落ちた銘柄は成功の行と失敗の行の2行を持つ。平均に入った銘柄だけを数える（#1375）。
    """
    if "total_return" not in df.columns:
        return len(df)
    ok = df[pd.to_numeric(df["total_return"], errors="coerce").notna()]
    keys = [c for c in ("market", "symbol") if c in ok.columns]
    count = len(ok.drop_duplicates(subset=keys)) if keys else len(ok)
    return count or None


def _wf_by_market(df: pd.DataFrame) -> Optional[list[WfMarketKPI]]:
    """市場ごとの銘柄数と平均を、KPI サマリーと同じ数え方で返す（market の列なしは None）。"""
    if "market" not in df.columns:
        return None
    return [
        WfMarketKPI(
            market=str(market),
            symbol_count=_count_success_symbols(group),
            net_return=_mean_metric(group, "total_return"),
            max_drawdown=_mean_metric(group, "max_drawdown"),
            sharpe_ratio=_mean_metric(group, "sharpe_ratio"),
        )
        for market, group in df.groupby("market", sort=True)
    ]


def _load_window_accuracy(analytics: AnalyticsQuery, days: int = _REPORT_DAYS) -> pd.DataFrame:
    """predicted_at（JST の日付）が直近 days 日の採点を、行数の上限で落とさずに取得する。

    prediction_accuracy は predicted_at 降順の先頭 limit 行だけを返す。取得した行が
    上限ちょうどで、しかも最も古い predicted_at がまだ窓の中なら、窓の古い側が
    切れているので上限を倍にして読み直す。窓での絞り込みは kpi.py に任せる。
    checked_at は採点し直しのたびに今に書き換わるため、判定に使わない（#1725）。
    """
    cutoff = window_start_jst(days)
    limit = _ACCURACY_PAGE_ROWS
    while True:
        df = analytics.prediction_accuracy(horizon=1, limit=limit, raise_on_error=True)
        if len(df) < limit or "predicted_at" not in df.columns:
            return df
        oldest = predicted_jst_date(df["predicted_at"]).min()
        if pd.isna(oldest) or oldest < cutoff:
            return df
        limit *= 2


def _load_monthly_kpis(
    analytics: AnalyticsQuery,
    accuracy_df: Optional[pd.DataFrame] = None,
    drift_since: Optional[datetime] = None,
) -> MonthlyKPI:
    """AnalyticsQuery から補助 KPI の材料を取得し、kpi.get_monthly_kpis で集約する。

    accuracy_df は読み込み済みの窓（_load_window_accuracy の戻り値）。省略時はここで読む。
    drift_since は production の版の境。閾値超過銘柄数を日次のドリフト検査と同じく境より後の
    採点だけで数える。None なら絞らない。Hit Rate は直近30日の期間の数字なので絞らない（#2576）。
    diff_summary の取得失敗だけは握りつぶして None（＝データなし）として扱う。
    精度・ドリフトの取得失敗は空の表にせず呼び出し元へ伝播させ、
    「データなし・ドリフト0件」のレポートを保存しない（#1306）。
    """
    try:
        diff_summary = analytics.paper_real_diff_summary(recent_days=_REPORT_DAYS)
    except Exception as e:
        logger.error(f"diff_summary 取得失敗: {e}", exc_info=True)
        diff_summary = None
    return get_monthly_kpis(
        diff_summary=diff_summary,
        accuracy_df=_load_window_accuracy(analytics) if accuracy_df is None else accuracy_df,
        drift_df=analytics.drift_summary(
            horizon=1, recent_n=_REPORT_DAYS, raise_on_error=True, since=drift_since
        ),
        drift_thresholds=load_drift_thresholds(),
    )


# ---------------------------------------------------------------------------
# パブリック API
# ---------------------------------------------------------------------------


def run_monthly_report(
    target_month: Optional[str] = None,
    *,
    analytics: AnalyticsQuery,
) -> MonthlyReportSummary:
    """
    月次KPIサマリーを集計して MonthlyReportSummary を返す。

    Args:
        target_month: 対象年月 "YYYY-MM"（省略時は当月）
        analytics: paper/real 乖離・予測精度・ドリフトの読み取りポート

    Returns:
        MonthlyReportSummary
    """
    if target_month is None:
        target_month = datetime.now().strftime("%Y-%m")

    generated_at = datetime.now().isoformat()

    # ---- Walk-Forward KPI ----
    wf_df, wf_file = _load_latest_wf_summary()
    net_return: Optional[float] = None
    max_drawdown: Optional[float] = None
    sharpe_ratio: Optional[float] = None
    symbol_count: Optional[int] = None
    wf_by_market: Optional[list[WfMarketKPI]] = []

    if wf_df is not None and not wf_df.empty:
        net_return = _mean_metric(wf_df, "total_return")
        max_drawdown = _mean_metric(wf_df, "max_drawdown")
        sharpe_ratio = _mean_metric(wf_df, "sharpe_ratio")
        symbol_count = _count_success_symbols(wf_df)
        wf_by_market = _wf_by_market(wf_df)

    # ---- 補助KPI ----
    kpi = _load_monthly_kpis(analytics)
    hit_rate = kpi.hit_rate
    avg_slippage = kpi.avg_slippage

    summary = MonthlyReportSummary(
        generated_at=generated_at,
        target_month=target_month,
        net_return=net_return,
        max_drawdown=max_drawdown,
        sharpe_ratio=sharpe_ratio,
        hit_rate=hit_rate,
        avg_slippage=avg_slippage,
        wf_snapshot_file=wf_file,
        symbol_count=symbol_count,
        wf_by_market=wf_by_market,
    )
    logger.info(
        f"月次レポート生成: {target_month} "
        f"NetReturn={net_return} Sharpe={sharpe_ratio} MDD={max_drawdown} "
        f"HitRate={hit_rate} AvgSlippage={avg_slippage}"
    )
    return summary


def _market_drift_lines(drift_result: Any) -> list[str]:
    """週次 Hit Rate トレンドの節の、市場ごとの表の行（#2673）。

    全体の値は jp と us を混ぜた1つの的中率で、jp だけの下がりが薄まるため、
    市場ごとの当週・平均・低下率・検知を並べる。市場ごとの結果が無ければ何も出さない。
    平均に入った週（#3031）は、既存の行の並びを崩さないよう末尾の列に置く。
    """
    markets = getattr(drift_result, "by_market", None) or []
    if not markets:
        return []
    lines = [
        f"| 市場 | 当週 | 当週 Hit Rate | 過去 {drift_result.alert_weeks} 週平均 "
        "| 低下率 | ドリフト検知 | 平均に入った週 | 予想の上げ率 | 実際の上げ率 | 判定しない理由 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m in markets:
        if m.current_week is None:
            detected = "データ不足"
        else:
            detected = _detected_text(m)
        used = _avg_weeks_text(m)
        lines.append(
            f"| {m.market} | {m.current_week or 'N/A'} | {_pct(m.current_hit_rate)} "
            f"| {_pct(m.avg_hit_rate)} | {_pct(m.drop_ratio)} | {detected} | {used} "
            f"| {_pct(getattr(m, 'current_predicted_up_rate', None))} "
            f"| {_pct(getattr(m, 'current_actual_up_rate', None))} | {_skip_text(m)} |"
        )
    return lines + [""]


def _detected_text(result: Any) -> str:
    """ドリフト検知の欄。予想の向きの片寄りで判定しなかった回は「判定しない」（#3389）。"""
    if getattr(result, "skip_reason", None):
        return "判定しない"
    return "**YES ⚠️**" if result.is_drifted else "なし"


def _skip_text(result: Any) -> str:
    """判定しない理由と片寄った週（例 `予想の向きの片寄り（片寄った週: 2026-11-16）`。#3389）。

    判定したなら空。
    """
    reason = getattr(result, "skip_reason", None)
    if not reason:
        return ""
    weeks = getattr(result, "skewed_weeks", None) or []
    if not weeks:
        return str(reason)
    return f"{reason}（片寄った週: {', '.join(weeks)}）"


def _avg_weeks_text(result: Any) -> str:
    """過去の平均に実際に入った週の数と最も古い週（例 `3週（2026-10-26 から）`。#3031）。

    設定の週数より少ない・間の空いた週の平均を読み分けるために添える。不明なら N/A。
    """
    used = getattr(result, "avg_weeks_used", None)
    oldest = getattr(result, "avg_oldest_week", None)
    if used is None:
        return "N/A"
    if oldest is None:
        return f"{used}週"
    return f"{used}週（{oldest} から）"


def save_monthly_report_to_file(
    summary: MonthlyReportSummary,
    drift_checker: Optional[Callable[[], Any]] = None,
    *,
    analytics: AnalyticsQuery,
    baseline_fn: Optional[BaselineFn] = None,
    drift_since: Optional[datetime] = None,
    challenger_since: Optional[datetime] = None,
    roundtrip_orders_loader: Optional[OrdersLoader] = None,
    roundtrip_split_loader: Optional[SplitLoaderFactory] = None,
    regime_leverage_rows_loader: Optional[RegimeLeverageRowsLoader] = None,
    index_strategies_dir: Optional[str] = None,
    allocation_equity_loader: Optional[AllocationEquityLoader] = None,
) -> str:
    """
    月次KPIサマリーを Markdown ファイルとして保存する（R-203）。

    保存先: results/monthly/YYYY-MM_report.md

    Args:
        summary: run_monthly_report() が返す MonthlyReportSummary
        drift_checker: 週次 Hit Rate ドリフト検査を実行するコールバック（省略可）
        analytics: paper/real 乖離・予測精度・ドリフトの読み取りポート
        baseline_fn: 基準の物差し（prediction.baseline_metrics）。合成ルートが渡す（#1816）
        drift_since: production の版の境。閾値超過銘柄数をこれより後の採点だけで数える。
            合成ルートが渡す。None なら絞らない（#2576）
        challenger_since: 今の challenger の版の境。市場別の challenger の節をこれより後の
            採点だけで数える。合成ルートが渡す。None なら絞らない（#3433）
        roundtrip_orders_loader: 紙の約定した買いと売りの読み手。合成ルートが渡す。
            None なら紙の往復の節は「データなし」（#3012）
        roundtrip_split_loader: 分割を直せなかった銘柄のリストを受け取り、分割の読み手を
            返す作り手。合成ルートが渡す（#3012）
        regime_leverage_rows_loader: 紙のレジームレバレッジ戦略の regime_leverage_log の行の
            読み手。合成ルートが渡す。None ならその節は「データなし」（#3140）
        index_strategies_dir: 指数の流れの戦略のバックテストの結果の置き場。合成ルートが渡す。
            None ならその節は「データなし」（#3347）
        allocation_equity_loader: 紙の配分戦略の日次の評価額の系列の読み手。合成ルートが
            渡す。None ならその節は「データなし」（#3658）

    Returns:
        保存先ファイルパス
    """
    output_dir = Path(get_results_dir()) / "monthly"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{summary.target_month}_report.md"

    # paper/real 乖離サマリー・ドリフト集計
    accuracy_df = _load_window_accuracy(analytics)
    _kpi = _load_monthly_kpis(analytics, accuracy_df, drift_since)
    diff = _kpi.diff_summary
    drift_count = _kpi.drift_count
    # 件数が0のときの平均はアダプタが 0.0 で補った値なので、計測値として出さない
    # 約定したペーパーの行が0件の窓（約定待ち・失効だけ）も同じく出さない（#1334）
    has_paper_fills = (
        diff["tracked_count"] > 0 and diff.get("paper_filled_count", diff["tracked_count"]) > 0
    )
    has_comparable = diff["comparable_count"] > 0
    price_diff_text = f"¥{diff['avg_abs_price_diff']:.2f}" if has_comparable else "N/A"
    diff_ratio_text = f"{diff['avg_abs_diff_ratio'] * 100:.4f}%" if has_comparable else "N/A"
    paper_slippage_text = _pct(diff["avg_paper_slippage"]) if has_paper_fills else "N/A"
    real_slippage_text = _pct(diff["avg_real_slippage"]) if has_comparable else "N/A"

    # 週次 Hit Rate ドリフト
    if drift_checker is not None:
        try:
            drift_result = drift_checker()
        except Exception as e:
            logger.error("週次 Hit Rate ドリフト検査失敗: %s", e, exc_info=True)
            drift_result = None
    else:
        drift_result = None

    def _drift_row(label: str, val) -> str:
        return f"| {label} | {val} |"

    def _count(val: Optional[int]) -> str:
        return "N/A" if val is None else str(val)

    weekly_lines = ["## 週次 Hit Rate トレンド", ""]
    if drift_result is not None and drift_result.current_week is not None:
        weekly_lines += [
            "| 項目 | 値 |",
            "|---|---|",
            _drift_row("当週", drift_result.current_week),
            _drift_row("当週 Hit Rate", _pct(drift_result.current_hit_rate)),
            _drift_row("当週 銘柄数", _count(getattr(drift_result, "current_symbols", None))),
            _drift_row("当週 サンプル数", _count(getattr(drift_result, "current_samples", None))),
            _drift_row(
                f"過去 {drift_result.alert_weeks} 週平均 Hit Rate",
                _pct(drift_result.avg_hit_rate),
            ),
            _drift_row("平均に入った週", _avg_weeks_text(drift_result)),
            _drift_row("低下率", _pct(drift_result.drop_ratio)),
            _drift_row("ドリフト検知", _detected_text(drift_result)),
            _drift_row("アラート閾値", _pct(drift_result.alert_threshold)),
            _drift_row(
                "当週 予想の上げ率",
                _pct(getattr(drift_result, "current_predicted_up_rate", None)),
            ),
            _drift_row(
                "当週 実際の上げ率", _pct(getattr(drift_result, "current_actual_up_rate", None))
            ),
        ]
        if getattr(drift_result, "skip_reason", None):
            weekly_lines.append(_drift_row("判定しない理由", _skip_text(drift_result)))
        weekly_lines.append("")
        weekly_lines += _market_drift_lines(drift_result)
    else:
        weekly_lines += ["週次スナップショットデータなし（2 週分以上必要）", ""]

    lines = [
        f"# StockFixer 月次レポート {summary.target_month}",
        "",
        f"生成日時: {summary.generated_at}",
        "",
        "## KPI サマリー",
        "",
        "| 指標 | 値 |",
        "|---|---|",
        f"| Net Return | {_pct(summary.net_return)} |",
        f"| Max Drawdown | {_pct(summary.max_drawdown)} |",
        f"| Sharpe Ratio | {_f2(summary.sharpe_ratio)} |",
        f"| Hit Rate | {_pct(summary.hit_rate)} |",
        f"| Avg Slippage | {_pct(summary.avg_slippage)} |",
        f"| 集計銘柄数 | {summary.symbol_count or 'N/A'} |",
        f"| WF スナップショット | {summary.wf_snapshot_file or 'N/A'} |",
        "",
        *wf_market_lines(summary.wf_by_market),
        *market_baseline_lines(accuracy_df, baseline_fn, challenger_since=challenger_since),
        *weekly_lines,
        "## paper/real 乖離（直近30日）",
        "",
        "| 指標 | 値 |",
        "|---|---|",
        f"| 追跡件数 | {diff['tracked_count']} |",
        f"| 比較可能件数 | {diff['comparable_count']} |",
        f"| 平均price乖離 | {price_diff_text} |",
        f"| 平均乖離率 | {diff_ratio_text} |",
        f"| Paper Slippage | {paper_slippage_text} |",
        f"| Real Slippage | {real_slippage_text} |",
        "",
        "Slippage は損の向きを正にした値（買いは高く、売りは安く約定するほど正）。",
        "",
        *drift_section_lines(
            drift_count, _kpi.drift_breakdown, _kpi.drift_not_evaluated, drift_since
        ),
        *paper_weeks_lines(str(Path(get_results_dir()) / "paper"), summary.target_month),
        *rule_accuracy_lines(str(Path(get_results_dir()) / "rule_accuracy"), summary.target_month),
        *order_gate_lines(str(Path(get_results_dir()) / "orders"), summary.target_month),
        *shadow_weeks_lines(
            str(Path(get_results_dir()) / "accuracy" / "shadow"), summary.target_month
        ),
        *horizon_exit_lines(str(Path(get_results_dir()) / "horizon_exit"), summary.target_month),
        *pre_close_lines(str(Path(get_results_dir()) / "pre_close_alerts"), summary.target_month),
        *direction_lines(
            str(Path(get_results_dir()) / "prediction_invariants"),
            str(Path(get_results_dir()) / "challenger_direction"),
            summary.target_month,
        ),
        *paper_roundtrip_lines(
            summary.target_month, roundtrip_orders_loader, roundtrip_split_loader
        ),
        *regime_leverage_lines(summary.target_month, regime_leverage_rows_loader),
        *allocation_lines(summary.target_month, allocation_equity_loader),
        *index_strategies_lines(index_strategies_dir, summary.target_month),
        *settle_lines(str(Path(get_results_dir()) / "settle"), summary.target_month),
        *data_fetch_lines(str(Path(get_results_dir()) / "data_fetch"), summary.target_month),
        *backtest_promotion_lines(
            str(Path(get_results_dir()) / "backtest_promotion"), summary.target_month
        ),
        *prediction_coverage_lines(
            str(Path(get_results_dir()) / "prediction_coverage"), summary.target_month
        ),
        *ops_alerts_lines(str(Path(get_results_dir()) / "ops_alerts"), summary.target_month),
        *unified_training_lines(
            str(Path(get_results_dir()) / "unified_training"), summary.target_month
        ),
        *accuracy_skip_lines(str(Path(get_results_dir()) / "accuracy_skips"), summary.target_month),
        *optimize_run_lines(str(Path(get_results_dir()) / "optimize_runs"), summary.target_month),
    ]

    output_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("月次レポートを保存: %s", output_path)
    return str(output_path)
