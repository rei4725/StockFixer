"""
運用監視ダッシュボード CLI（R-303）

損益・ドリフト・paper/real 乖離・実験結果を横断表示する read-only CLI。
将来の C#/Web UI にも流用しやすいよう各セクションを独立した集計関数に分離している。

使い方:
    from src.infrastructure.persistence.analytics_query import PostgresAnalyticsQuery
    from src.reporting.dashboard import run_dashboard
    run_dashboard(recent_days=30, drift_n=20, analytics=PostgresAnalyticsQuery())
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Optional, Protocol

import pandas as pd
from tabulate import tabulate  # type: ignore[import-untyped]

from src.domain.ports import AnalyticsQuery
from src.reporting.drift_thresholds import (
    DriftSelection,
    DriftThresholds,
    load_drift_thresholds,
    select_drifted_symbols,
)
from src.reporting.kpi import (
    BELOW_MIN_SAMPLES,
    NO_CURRENT_SYMBOLS,
    NO_ROWS,
    drop_stale_symbols,
)
from src.reporting.monthly import run_monthly_report
from src.reporting.monthly_drift import not_evaluated_line
from src.reporting.types import DriftNotEvaluatedMonth
from src.utils.db import load_experiment_runs
from src.utils.logger import get_logger

logger = get_logger(__name__)

# 最後の予想がこの日数より古い銘柄は、予想の止まった銘柄として数えない。
# 日次のドリフト検査（orchestration/jobs/drift_check.py の _STALE_DAYS）と同じ日数（#3028）
_DRIFT_STALE_DAYS = 10


def _now_jst_str() -> str:
    """現在時刻を JST 表示の文字列で返す。"""
    now = datetime.now()
    return now.strftime("%Y-%m-%d %H:%M:%S") + " JST"


# ---------------------------------------------------------------------------
# セクション別集計関数（将来の Web API にも流用可能）
# ---------------------------------------------------------------------------


def _section_monthly_kpi(analytics: AnalyticsQuery) -> Optional[list[list]]:
    """月次 KPI を表形式の行リストで返す。なければ None。"""
    summary = run_monthly_report(analytics=analytics)

    def _pct(val: Optional[float]) -> str:
        return f"{val * 100:.2f}%" if val is not None else "N/A"

    def _f2(val: Optional[float]) -> str:
        return f"{val:.4f}" if val is not None else "N/A"

    return [
        ["Net Return", _pct(summary.net_return)],
        ["Max Drawdown", _pct(summary.max_drawdown)],
        ["Sharpe Ratio", _f2(summary.sharpe_ratio)],
        ["Hit Rate", _pct(summary.hit_rate)],
        ["Avg Slippage", _pct(summary.avg_slippage)],
        ["集計銘柄数", str(summary.symbol_count) if summary.symbol_count is not None else "N/A"],
        ["対象年月", summary.target_month],
        ["WF スナップショット", summary.wf_snapshot_file or "N/A"],
    ]


@dataclass(frozen=True)
class _DriftResult:
    """ドリフト状況の節の中身。not_evaluated は判定した銘柄が0の回の理由（#3434）。"""

    rows: list[list]
    exceeded_count: int
    selection: Optional[DriftSelection]
    not_evaluated: Optional[DriftNotEvaluatedMonth]


def _evaluate_drift(
    analytics: AnalyticsQuery,
    drift_n: int,
    drift_since: Optional[datetime] = None,
    thresholds: Optional[DriftThresholds] = None,
) -> _DriftResult:
    """
    ドリフト超過銘柄の行リストと超過件数と判定の結果と、判定0銘柄の理由を返す。

    日次のドリフト検査・月報と同じ物差しで数える（#3028）。最後の予想が
    _DRIFT_STALE_DAYS 日より古い銘柄を外し、select_drifted_symbols でサンプル数の下限と
    中央値に合わせた実効の線を当てる。thresholds が None なら load_drift_thresholds() で読む。

    drift_since は production の版の境（UTC）。渡すとその後に予想した採点の行だけで数える。
    None なら境で絞らない（#2593）。

    判定した銘柄が0の回（境の後の採点が無い・古い銘柄を外すと残らない・全銘柄が
    最小サンプル数に届かない）は、月報（#3420）と同じ語の理由を not_evaluated に入れる（#3434）。
    """
    resolved = thresholds or load_drift_thresholds()
    df = analytics.drift_summary(horizon=1, recent_n=drift_n, since=drift_since)
    if df is None or df.empty:
        return _DriftResult([], 0, None, DriftNotEvaluatedMonth(NO_ROWS, 0, resolved.min_samples))

    cutoff = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=_DRIFT_STALE_DAYS)
    df = drop_stale_symbols(df, cutoff)
    if df.empty:
        return _DriftResult(
            [], 0, None, DriftNotEvaluatedMonth(NO_CURRENT_SYMBOLS, 0, resolved.min_samples)
        )

    selection = select_drifted_symbols(df, resolved)
    if selection.n_evaluated == 0:
        reason = DriftNotEvaluatedMonth(BELOW_MIN_SAMPLES, len(df), resolved.min_samples)
        return _DriftResult([], 0, selection, reason)
    exceeded = selection.triggered
    rows = []
    for _, row in exceeded.iterrows():
        rows.append(
            [
                row.get("market", ""),
                row.get("symbol", ""),
                f"{row.get('mean_abs_error', float('nan')):.4f}",
                f"{row.get('direction_accuracy', float('nan')):.4f}",
                int(row.get("n_samples", 0)),
            ]
        )
    return _DriftResult(rows, len(exceeded), selection, None)


def _section_drift(
    analytics: AnalyticsQuery,
    drift_n: int,
    drift_since: Optional[datetime] = None,
    thresholds: Optional[DriftThresholds] = None,
) -> tuple[list[list], int, Optional[DriftSelection]]:
    """
    ドリフト超過銘柄の行リストと超過件数と判定の結果を返す（_evaluate_drift の前の形）。

    Returns:
        (rows, exceeded_count, selection)
        rows: tabulate 用の行リスト
        exceeded_count: 閾値超過銘柄数
        selection: 判定の結果（実効の線と判定した銘柄数）。表が空なら None
    """
    result = _evaluate_drift(analytics, drift_n, drift_since, thresholds)
    return result.rows, result.exceeded_count, result.selection


def _print_drift(drift: _DriftResult, drift_since: Optional[datetime]) -> None:
    """ドリフト状況の節の中身を標準出力に書く。

    判定した銘柄が0の回は「閾値超過なし」と書かず、理由の1行と「閾値超過銘柄数: N/A」を
    書く（語は月報 monthly_drift.py と同じ。#3434）。
    """
    if drift.not_evaluated is not None:
        print(f"  {not_evaluated_line(drift.not_evaluated, drift_since)}")
        print("  閾値超過銘柄数: N/A")
        return
    selection = drift.selection
    if selection is not None:
        print(
            f"  実効の閾値: mean_abs_error >= {selection.mae_threshold:.4f}"
            f" または direction_accuracy <= {selection.hit_rate_threshold:.4f}"
            "（日次のドリフト検査と同じ）"
        )
        print(f"  判定した銘柄数: {selection.n_evaluated}")
    if drift.exceeded_count == 0:
        print("  閾値超過なし")
    else:
        print(f"  閾値超過銘柄数: {drift.exceeded_count}")
        print(
            tabulate(
                drift.rows,
                headers=["market", "symbol", "mean_abs_error", "direction_accuracy", "n"],
                tablefmt="simple",
            )
        )


def _section_paper_real_diff(d: dict) -> list[list]:
    """paper/real 乖離サマリーを表形式の行リストで返す。

    Args:
        d: AnalyticsQuery.paper_real_diff_summary() の戻り値
    """
    # 件数が0のときの平均・最大はアダプタが 0.0 で補った値なので、計測値として出さない
    # （月報 monthly.py と同じ線。#2797）
    has_paper_fills = d["tracked_count"] > 0 and d.get("paper_filled_count", d["tracked_count"]) > 0
    has_comparable = d["comparable_count"] > 0
    na = "N/A"
    return [
        ["追跡件数", str(d["tracked_count"])],
        ["比較可能件数", str(d["comparable_count"])],
        [
            "Paper Slippage 平均",
            f"{d['avg_paper_slippage'] * 100:.4f}%" if has_paper_fills else na,
        ],
        [
            "Real Slippage 平均",
            f"{d['avg_real_slippage'] * 100:.4f}%" if has_comparable else na,
        ],
        [
            "価格乖離率 平均 (abs)",
            f"{d['avg_abs_diff_ratio'] * 100:.4f}%" if has_comparable else na,
        ],
        [
            "価格乖離 最大 (abs)",
            f"¥{d['max_abs_price_diff']:.2f}" if has_comparable else na,
        ],
    ]


class PaperPnlSource(Protocol):
    """ペーパーの損益と保有の評価を返すもの（PaperBroker）。

    reporting は trading を import できない（BC 独立性契約）ため、合成ルートが注入する。
    """

    def get_pnl_summary(self) -> dict[str, Any]: ...

    def get_positions(self) -> list[dict[str, Any]]: ...

    def get_short_positions(self) -> list[dict[str, Any]]: ...


def _sum_unrealized(positions: list[dict[str, Any]]) -> tuple[float, int]:
    """含み損益の合計と、評価できない（NaN の）建玉の数を返す。"""
    total = 0.0
    unvalued = 0
    for p in positions:
        pnl = float(p.get("unrealized_pnl", math.nan))
        if math.isnan(pnl):
            unvalued += 1
            continue
        total += pnl
    return total, unvalued


def _section_paper_balance(broker: PaperPnlSource) -> list[list]:
    """
    paper トレードの残高・損益サマリーを行リストで返す。

    実現損益と残高は get_pnl_summary()、含み損益は get_positions()・get_short_positions()
    の評価から出す（#1178）。評価できない建玉は合計に足さず、件数を行に出す。
    """
    summary = broker.get_pnl_summary()
    realized_pnl = float(summary["realized_pnl"])
    balance = float(summary["balance"])

    positions = broker.get_positions()
    short_positions = broker.get_short_positions()
    long_unrealized, long_unvalued = _sum_unrealized(positions)
    short_unrealized, short_unvalued = _sum_unrealized(short_positions)

    total_pnl = realized_pnl + long_unrealized + short_unrealized

    return [
        ["残高 (現金)", f"¥{balance:,.0f}"],
        ["実現損益", f"¥{realized_pnl:,.0f}"],
        ["含み損益（買い持ち）", f"¥{long_unrealized:,.0f}"],
        ["含み損益（空売り）", f"¥{short_unrealized:,.0f}"],
        ["合計損益", f"¥{total_pnl:,.0f}"],
        ["評価できない建玉数", str(long_unvalued + short_unvalued)],
        ["ロングポジション数", str(len(positions))],
        ["空売りポジション数", str(len(short_positions))],
    ]


def _is_walk_forward_params(raw: Any) -> bool:
    """experiment_runs の params_json が Walk-Forward の記録なら True を返す。

    新しい行は record_kind="walk_forward"、古い行は n_splits を持つ（#2948）。
    """
    params = raw
    if isinstance(raw, str):
        try:
            params = json.loads(raw)
        except ValueError:
            return False
    if not isinstance(params, dict):
        return False
    return params.get("record_kind") == "walk_forward" or "n_splits" in params


def _section_model_accuracy(limit: int) -> list[list]:
    """
    experiment_runs から直近の実験結果をモデル別に集計し行リストで返す。

    モデル名でグループ化し、平均 directional_accuracy / rmse を表示する。
    Walk-Forward の行（directional_accuracy に勝率を持つ古い行を含む）は混ぜない（#2948）。
    """
    df = load_experiment_runs(limit=limit)
    if df is None or df.empty:
        return []

    req_cols = {"model_name", "directional_accuracy", "rmse"}
    if not req_cols.issubset(df.columns):
        return []

    if "params_json" in df.columns:
        df = df[~df["params_json"].map(_is_walk_forward_params)]
        if df.empty:
            return []

    grp = (
        df.groupby("model_name")
        .agg(
            avg_da=pd.NamedAgg(column="directional_accuracy", aggfunc="mean"),
            avg_rmse=pd.NamedAgg(column="rmse", aggfunc="mean"),
            count=pd.NamedAgg(column="model_name", aggfunc="count"),
        )
        .reset_index()
        .sort_values("avg_da", ascending=False)
    )

    rows = []
    for _, row in grp.iterrows():
        da = row["avg_da"]
        rmse = row["avg_rmse"]
        da_str = f"{da:.4f}" if da is not None and not math.isnan(float(da)) else "N/A"
        rmse_str = f"{rmse:.6f}" if rmse is not None and not math.isnan(float(rmse)) else "N/A"
        rows.append([row["model_name"], da_str, rmse_str, int(row["count"])])
    return rows


# ---------------------------------------------------------------------------
# メインエントリ
# ---------------------------------------------------------------------------


def run_dashboard(
    recent_days: int = 30,
    drift_n: int = 20,
    *,
    analytics: AnalyticsQuery,
    paper_broker: PaperPnlSource,
    drift_since: Optional[datetime] = None,
) -> None:
    """
    運用監視ダッシュボードを標準出力に表示する（read-only）。

    各セクションは独立した try/except でラップされているため、
    1 セクション失敗しても残りのセクションを表示し続ける。

    Args:
        recent_days: paper/real 乖離・月次 KPI の集計期間（日）
        drift_n: ドリフト判定に使う直近サンプル数（銘柄ごと）
        analytics: paper/real 乖離・予測精度・ドリフトの読み取りポート
        paper_broker: ペーパーの損益と保有の評価を返すもの（PaperBroker）
        drift_since: ドリフト状況を数える production の版の境（UTC）。reporting は prediction を
            import できないため合成ルートが読んで渡す。None なら境で絞らない（#2593）。
            月次 KPI の Hit Rate は直近の期間の数字のまま変えない
    """
    print("=" * 60)
    print("  StockFixer 運用監視ダッシュボード")
    print("=" * 60)
    print(f"生成日時: {_now_jst_str()}")
    print(f"集計期間: 直近 {recent_days} 日 / ドリフト直近 {drift_n} 件")
    print()

    # --- [1] 月次 KPI ---
    print("--- [1] 月次 KPI ---")
    try:
        rows = _section_monthly_kpi(analytics)
        if rows:
            print(tabulate(rows, headers=["指標", "値"], tablefmt="simple"))
        else:
            print("  データなし")
    except Exception as e:
        logger.error("月次 KPI 取得失敗: %s", e, exc_info=True)
        print(f"  取得失敗: {e}")
    print()

    # --- [2] ドリフト状況 ---
    print(f"--- [2] ドリフト状況（直近 {drift_n} 件）---")
    print(
        f"  production の版の境: {drift_since.isoformat() if drift_since else '不明（絞らない）'}"
    )
    try:
        _print_drift(_evaluate_drift(analytics, drift_n, drift_since), drift_since)
    except Exception as e:
        logger.error("ドリフト取得失敗: %s", e, exc_info=True)
        print(f"  取得失敗: {e}")
    print()

    # --- [3] paper/real 乖離 ---
    print(f"--- [3] paper/real 乖離（直近 {recent_days} 日）---")
    try:
        rows = _section_paper_real_diff(analytics.paper_real_diff_summary(recent_days=recent_days))
        print(tabulate(rows, headers=["指標", "値"], tablefmt="simple"))
    except Exception as e:
        logger.error("paper/real 乖離取得失敗: %s", e, exc_info=True)
        print(f"  取得失敗: {e}")
    print()

    # --- [4] ペーパートレード残高・損益 ---
    print("--- [4] ペーパートレード残高・損益 ---")
    try:
        rows = _section_paper_balance(paper_broker)
        print(tabulate(rows, headers=["項目", "値"], tablefmt="simple"))
    except Exception as e:
        logger.error("ペーパー残高取得失敗: %s", e, exc_info=True)
        print(f"  取得失敗: {e}")
    print()

    # --- [5] 最近のモデル精度 ---
    _exp_limit = max(recent_days * 5, 100)
    print(f"--- [5] 最近のモデル精度（直近 {_exp_limit} 件の experiment_runs から集計）---")
    try:
        rows = _section_model_accuracy(limit=_exp_limit)
        if rows:
            print(
                tabulate(
                    rows,
                    headers=["model_name", "avg_direction_acc", "avg_rmse", "runs"],
                    tablefmt="simple",
                )
            )
        else:
            print("  データなし")
    except Exception as e:
        logger.error("モデル精度取得失敗: %s", e, exc_info=True)
        print(f"  取得失敗: {e}")
    print()

    print("=" * 60)
