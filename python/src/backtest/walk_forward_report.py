"""
Walk-Forward 比較レポートパイプライン

標準条件で全銘柄の Walk-Forward 検証を実行し、
前回スナップショットとの差分比較レポートを保存する。
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

import pandas as pd

from src.backtest.execution import default_slippage_for
from src.backtest.pipeline import run_backtest_walk_forward
from src.backtest.walk_forward_code_version import (
    CODE_VERSION_COLUMN,
    backtest_code_version,
    previous_versions,
    version_counts,
    version_markdown_lines,
)
from src.backtest.walk_forward_progress import (
    PartialState,
    append_partial_row,
    done_keys,
    drop_error_rows,
    load_partial_state,
    mark_done,
    mark_writing,
    other_done_totals,
    partial_path,
    remove_other_weeks,
    row_key,
    start_partial,
    targets_key,
    week_key_at,
)
from src.utils.data_path_utils import ensure_dir, get_results_dir
from src.utils.db.experiment import generate_run_id, save_experiment_run
from src.utils.logger import get_logger

logger = get_logger(__name__)

_REPORT_METRICS = [
    "total_return",
    "sharpe_ratio",
    "max_drawdown",
    "gross_total_return",
    "gross_sharpe_ratio",
    "gross_max_drawdown",
    "cost_impact_return",
    "cost_impact_cash",
    "win_rate",
    "profit_factor",
    "num_trades",
    "short_return",
    "short_num_trades",
]

# 戻り値（完了の知らせ）と md に載せる失敗の銘柄の件数と、1件のエラーの長さ（#2495）
_FAILED_RESULT_LIMIT = 5
_FAILED_MARKDOWN_LIMIT = 30
_FAILED_ERROR_MAX_CHARS = 150


def _numeric_mean(df: pd.DataFrame, columns: list[str]) -> dict[str, Any]:
    available = [c for c in columns if c in df.columns]
    if not available:
        return {}
    work = df[available].copy()
    for col in work.columns:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    return {str(k): v for k, v in work.mean().to_dict().items()}


def _summarize_wf_result(wf_df: pd.DataFrame, market: str, symbol: str) -> dict[str, Any]:
    summary = _numeric_mean(wf_df, _REPORT_METRICS)
    summary["market"] = market
    summary["symbol"] = symbol
    summary["fold_count"] = int(len(wf_df))
    return summary


def _find_latest_summary_csv(report_dir: Path, exclude: Optional[Path] = None) -> Optional[Path]:
    candidates = sorted(report_dir.glob("wf_summary_*.csv"), reverse=True)
    for path in candidates:
        if exclude is not None and path.resolve() == exclude.resolve():
            continue
        return path
    return None


def _build_comparison(current_df: pd.DataFrame, prev_df: Optional[pd.DataFrame]) -> pd.DataFrame:
    current = current_df.copy()
    if prev_df is None or prev_df.empty:
        # 初回実行時は current のみ返す
        current["has_previous"] = False
        return current

    merged = current.merge(
        prev_df,
        on=["market", "symbol"],
        how="left",
        suffixes=("_current", "_prev"),
    )

    delta_metrics = [
        "total_return",
        "sharpe_ratio",
        "max_drawdown",
        "gross_total_return",
        "gross_sharpe_ratio",
        "gross_max_drawdown",
        "cost_impact_return",
        "cost_impact_cash",
        "win_rate",
        "profit_factor",
        "num_trades",
        "short_return",
        "short_num_trades",
    ]
    for metric in delta_metrics:
        cur = f"{metric}_current"
        prv = f"{metric}_prev"
        if cur in merged.columns and prv in merged.columns:
            merged[f"delta_{metric}"] = pd.to_numeric(merged[cur], errors="coerce") - pd.to_numeric(
                merged[prv], errors="coerce"
            )

    col = merged.get("total_return_prev")
    merged["has_previous"] = col.notna() if col is not None else False
    return merged


# 週のジョブ（orchestration/jobs/weekly.py）が渡す条件の写し。これと違う条件の回は試しの回（#3331）
WEEKLY_JOB_PARAMS: dict[str, Any] = {
    "model_type": "XGBoostModel",
    "source": "file",
    "n_splits": 5,
    "threshold": 0.0,
    "initial_cash": 1_000_000,
    "fee_rate": 0.001,
    "slippage": None,
    "ensemble": False,
}


def _is_weekly_job_params(run_params: dict[str, Any]) -> bool:
    """条件が週のジョブと同じか（#3331）。"""
    return run_params == WEEKLY_JOB_PARAMS


def _is_trial_run(
    limit_symbols: Optional[int], marks: list[dict[str, Any]], n_targets: int, target_set: str
) -> bool:
    """試しの回か。--limit-symbols の回と、同じ週に済んだ別の組の回より対象が少ない回（#3163）。"""
    if limit_symbols is not None:
        return True
    return any(total > n_targets for total in other_done_totals(marks, target_set))


def _failed_symbol_lines(rows: list[dict[str, Any]], limit: int) -> list[str]:
    """失敗した銘柄を `market/symbol: error` の列にする。多いときは先頭 limit 件と残りの件数（#2495）"""
    lines: list[str] = []
    for r in rows:
        if r.get("error") is None:
            continue
        error = " ".join(str(r["error"]).split())[:_FAILED_ERROR_MAX_CHARS]
        lines.append(f"{r.get('market')}/{r.get('symbol')}: {error}")
    if len(lines) > limit:
        return lines[:limit] + [f"ほか {len(lines) - limit} 件"]
    return lines


def _to_markdown_summary(
    comparison_df: pd.DataFrame,
    previous_path: Optional[Path],
    failed_symbols: Optional[list[str]] = None,
    version_lines: Optional[list[str]] = None,
) -> str:
    lines: list[str] = []
    lines.append("# Walk-Forward 比較レポート")
    lines.append("")
    lines.append(f"- generated_at: {datetime.now().isoformat()}")
    lines.append(f"- symbols: {len(comparison_df)}")
    lines.append(f"- previous_snapshot: {previous_path.name if previous_path else 'none'}")
    # バックテストのコードの版と、前回との違い・混ざり（#3922）
    lines.extend(version_lines or [])
    lines.append("")

    if failed_symbols:
        lines.append("## 失敗した銘柄")
        lines.append("")
        lines.extend(f"- {line}" for line in failed_symbols)
        lines.append("")

    if comparison_df.empty:
        lines.append("データがありません。")
        return "\n".join(lines)

    if "delta_total_return" in comparison_df.columns:
        valid = comparison_df[comparison_df["has_previous"] == True].copy()  # noqa: E712
        if not valid.empty:
            top = valid.sort_values("delta_total_return", ascending=False).head(10)
            bottom = valid.sort_values("delta_total_return", ascending=True).head(10)

            top_cols = [
                "market",
                "symbol",
                "total_return_current",
                "total_return_prev",
                "delta_total_return",
            ]
            bottom_cols = top_cols

            lines.append("## Total Return 改善 Top 10")
            lines.append("")
            lines.append(top[top_cols].to_string(index=False))
            lines.append("")
            lines.append("## Total Return 悪化 Top 10")
            lines.append("")
            lines.append(bottom[bottom_cols].to_string(index=False))
            lines.append("")

    # 前の回があると列名に _current が付くので、そちらを先に探す（#2308）
    overall_current_cols: dict[str, str] = {}
    for metric in ["total_return", "sharpe_ratio", "max_drawdown", "cost_impact_return"]:
        found = next(
            (c for c in [f"{metric}_current", metric] if c in comparison_df.columns),
            None,
        )
        if found is not None:
            overall_current_cols[metric] = found
    if overall_current_cols:
        overall = _numeric_mean(comparison_df, list(overall_current_cols.values()))
        lines.append("## 全体平均（current）")
        lines.append("")
        for metric, col in overall_current_cols.items():
            lines.append(f"- {metric}: {overall[col]:.6f}")
        lines.append("")

    # ロング単独 vs ロング+ショートの比較セクション
    short_return_col = next(
        (c for c in ["short_return_current", "short_return"] if c in comparison_df.columns),
        None,
    )
    if short_return_col is not None:
        short_df = comparison_df.copy()
        short_return_series = pd.to_numeric(short_df[short_return_col], errors="coerce").fillna(0)
        has_short = short_return_series.abs().sum() > 0

        if has_short:
            long_only_return_col = next(
                (c for c in ["total_return_current", "total_return"] if c in short_df.columns),
                None,
            )
            long_sharpe_col = next(
                (c for c in ["sharpe_ratio_current", "sharpe_ratio"] if c in short_df.columns),
                None,
            )
            long_mdd_col = next(
                (c for c in ["max_drawdown_current", "max_drawdown"] if c in short_df.columns),
                None,
            )

            long_return = (
                pd.to_numeric(short_df[long_only_return_col], errors="coerce").mean()
                if long_only_return_col
                else 0.0
            )
            long_sharpe = (
                pd.to_numeric(short_df[long_sharpe_col], errors="coerce").mean()
                if long_sharpe_col
                else 0.0
            )
            long_mdd = (
                pd.to_numeric(short_df[long_mdd_col], errors="coerce").mean()
                if long_mdd_col
                else 0.0
            )

            short_return_mean = float(short_return_series.mean())
            combined_return = long_return + short_return_mean

            short_num_col = next(
                (
                    c
                    for c in ["short_num_trades_current", "short_num_trades"]
                    if c in short_df.columns
                ),
                None,
            )
            short_num_mean = (
                pd.to_numeric(short_df[short_num_col], errors="coerce").mean()
                if short_num_col
                else 0.0
            )

            lines.append("## ロング単独 vs ロング+ショート 比較（全銘柄平均）")
            lines.append("")
            lines.append("| 指標 | total_return（ロング+ショート合算） | ロング+ショート |")
            lines.append("|------|-----------|----------------|")
            # total_returnにはショートPnL（cashベース）を含む合算値
            lines.append(f"| total_return | {long_return:.6f} | {combined_return:.6f} |")
            lines.append(f"| sharpe_ratio | {long_sharpe:.4f} | N/A（未計算）|")
            lines.append(f"| max_drawdown | {long_mdd:.6f} | N/A（未計算）|")
            lines.append(f"| short_return（平均） | 0.0 | {short_return_mean:.6f} |")
            lines.append(f"| short_num_trades（平均） | 0 | {short_num_mean:.1f} |")
            lines.append("")

    return "\n".join(lines)


def _record_row(
    rows: list[dict[str, Any]], progress_path: Optional[Path], row: dict[str, Any]
) -> None:
    """結果の行を溜め、途中のファイルにも書き足す（#1931）。条件の違う回は書かない（#3331）。"""
    rows.append(row)
    if progress_path is None:
        return
    try:
        append_partial_row(progress_path, row)
    except Exception as exc:
        logger.error(f"[WF] 途中のファイルへの書き足し失敗: {progress_path}: {exc}", exc_info=True)


def _mark(writer: Callable[[Path, Any], None], progress_path: Optional[Path], value: Any) -> None:
    """途中のファイルに印を書き足す。落ちてもレポートは書き終える（#2950）。"""
    if progress_path is None:
        return
    try:
        writer(progress_path, value)
    except Exception as exc:
        logger.error(
            f"[WF] 途中のファイルへの印の書き足し失敗: {progress_path}: {exc}", exc_info=True
        )


def run_walk_forward_comparison_report(
    tasks: list,
    model_type: str = "XGBoostModel",
    source: str = "file",
    n_splits: int = 5,
    threshold: float = 0.0,
    initial_cash: float = 1_000_000,
    fee_rate: float = 0.001,
    slippage: Optional[float] = None,
    ensemble: bool = False,
    limit_symbols: Optional[int] = None,
) -> dict[str, Any]:
    """
    標準条件で Walk-Forward 検証を全銘柄実行し、比較レポートを保存する。

    tasks は呼び出し元（orchestration 等）で load_target_symbols() して渡す。
    slippage が None なら市場別の既定（US 5bps・JP 10bps）を当てる。0.0 は明示指定として尊重する。

    Returns:
        保存先情報を含む辞書
    """
    targets = list(tasks)
    if limit_symbols is not None:
        targets = targets[:limit_symbols]

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_dir = Path(
        ensure_dir(str(Path(get_results_dir()) / "backtest" / "walk_forward_reports"))
    )

    # 同じ週の消えた回の済んだ銘柄を飛ばし、続きから進める（#1931）
    run_params: dict[str, Any] = {
        "model_type": model_type,
        "source": source,
        "n_splits": n_splits,
        "threshold": threshold,
        "initial_cash": initial_cash,
        "fee_rate": fee_rate,
        "slippage": slippage,
        "ensemble": ensemble,
    }
    target_keys = {(str(t.market), str(t.symbol)) for t in targets}
    # 印は対象の銘柄の組が同じ回のときだけ使う。試しの回の印で週の分を縮めない（#3152）
    target_set = targets_key(target_keys)
    # 条件が週のジョブと違う回は、途中のファイルを読まず書き直さず、本番の週の分を消さない（#3331）
    weekly_params = _is_weekly_job_params(run_params)
    progress_path: Optional[Path] = None
    state = PartialState()
    if weekly_params:
        week_key = week_key_at()
        remove_other_weeks(report_dir, week_key)
        progress_path = partial_path(report_dir, week_key)
        state = load_partial_state(progress_path, run_params, target_set)
    else:
        logger.info(
            f"[WF] 条件が週のジョブと違うので試しの回として途中のファイルを使わない: {run_params}"
        )
    # 同じ週・同じ条件で全部済んでいれば、回し直さず前に書いたファイルの道を返す（#2950）
    if state.done is not None and Path(str(state.done.get("summary_path"))).exists():
        logger.info(
            f"[WF] この週は済んでいるので回さない: {Path(str(progress_path)).name} "
            f"summary={Path(str(state.done['summary_path'])).name}"
        )
        return dict(state.done)
    # wf_summary を書いた後に消えた回は、同じ名前で書き直して同じ週の分を2つにしない（#2950）
    if state.writing_ts is not None:
        ts = state.writing_ts
    # 今回の対象の失敗の行は済みに数えず、途中のファイルからも除いて回し直す（#3759）
    kept_rows = drop_error_rows(state.rows, target_keys)
    rows: list[dict[str, Any]] = [r for r in kept_rows if row_key(r) in target_keys]
    finished = done_keys(rows)
    resumed = len(rows)
    failed = 0
    if progress_path is not None:
        if state.rows:
            logger.info(
                f"[WF] 途中のファイルから続ける: {progress_path.name} 済み={len(rows)} "
                f"失敗の回し直し={len(state.rows) - len(kept_rows)}"
            )
        # 対象の外の銘柄の済んだ行とほかの回の印も残し、全銘柄の回の続きを消さない（#3152）
        start_partial(progress_path, run_params, kept_rows, marks=state.marks)
    # この回のバックテストのコードの版を行ごとに残す。続きの条件には入れない（#3922）
    code_version = backtest_code_version()
    logger.info(f"[WF] バックテストのコードの版: {code_version}")

    for task in targets:
        market = task.market
        symbol = task.symbol
        if (str(market), str(symbol)) in finished:
            continue
        logger.info(f"[WF] 実行開始: {market}/{symbol}")
        try:
            _, _, wf_df = run_backtest_walk_forward(
                market=market,
                symbol=symbol,
                model_type=model_type,
                task_name="return_regression",
                threshold=threshold,
                source=source,
                n_splits=n_splits,
                initial_cash=initial_cash,
                fee_rate=fee_rate,
                slippage=slippage,
                ensemble=ensemble,
            )
            if wf_df is None or wf_df.empty:
                failed += 1
                _record_row(
                    rows,
                    progress_path,
                    {
                        "market": market,
                        "symbol": symbol,
                        "error": "wf_df is empty",
                        CODE_VERSION_COLUMN: code_version,
                    },
                )
                logger.warning(f"[WF] 空結果: {market}/{symbol}")
                continue

            summary = _summarize_wf_result(wf_df, market=market, symbol=symbol)
            summary[CODE_VERSION_COLUMN] = code_version
            _record_row(rows, progress_path, summary)
        except Exception as exc:
            failed += 1
            _record_row(
                rows,
                progress_path,
                {
                    "market": market,
                    "symbol": symbol,
                    "error": str(exc),
                    CODE_VERSION_COLUMN: code_version,
                },
            )
            logger.error(f"[WF] 実行失敗: {market}/{symbol}: {exc}", exc_info=True)
            continue
        # 実験記録（R-211）: WF実行ごとにパフォーマンスを記録する。
        # 記録だけが落ちても成績の行は成功のまま残し、失敗に数えない（#2611）
        try:
            save_experiment_run(
                run_id=generate_run_id(),
                market=market,
                symbol=symbol,
                model_name=model_type,
                trained_at=ts,
                # 勝率は方向正解率ではないので directional_accuracy に書かず params に残す（#2948）
                params={
                    "record_kind": "walk_forward",
                    "win_rate": summary.get("win_rate"),
                    "n_splits": n_splits,
                    "threshold": threshold,
                    "initial_cash": initial_cash,
                    "fee_rate": fee_rate,
                    # 実際に当てたフラットの片道スリッページ率を残す（#993）
                    "slippage": (default_slippage_for(market) if slippage is None else slippage),
                    "slippage_is_market_default": slippage is None,
                    "ensemble": ensemble,
                    "total_return": summary.get("total_return"),
                    "sharpe_ratio": summary.get("sharpe_ratio"),
                },
            )
        except Exception as exc:
            logger.error(
                f"[WF] 実験記録の保存失敗: {market}/{symbol}: {type(exc).__name__}: {exc}",
                exc_info=True,
            )
        logger.info(f"[WF] 実行完了: {market}/{symbol}")

    current_df = pd.DataFrame(rows)
    if state.writing_ts is None:
        _mark(lambda p, v: mark_writing(p, v, target_set), progress_path, ts)
    # 試しの回は wf_summary_ で始まらない名前で書き、月報・流れの表・翌週の比べに読ませない（#3163）
    # 条件が週のジョブと違う回も試しの回とする（#3331）
    trial = not weekly_params or _is_trial_run(limit_symbols, state.marks, len(targets), target_set)
    prefix = "wf_trial_" if trial else "wf_"
    summary_path = report_dir / f"{prefix}summary_{ts}.csv"
    current_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    previous_path = _find_latest_summary_csv(report_dir, exclude=summary_path)
    prev_df: Optional[pd.DataFrame] = None
    if previous_path is not None:
        try:
            prev_df = pd.read_csv(previous_path)
        except Exception as exc:
            logger.warning(f"前回サマリー読込失敗: {previous_path}: {exc}", exc_info=True)

    comparison_df = _build_comparison(current_df, prev_df)
    comparison_path = report_dir / f"{prefix}comparison_{ts}.csv"
    comparison_df.to_csv(comparison_path, index=False, encoding="utf-8-sig")

    # 前回と版が違う・前回に版の記録が無い・この回に版が混ざる旨を md の頭に書く（#3922）
    counts = version_counts(rows)
    version_lines = version_markdown_lines(
        code_version, counts, prev_df is not None, previous_versions(prev_df)
    )
    markdown = _to_markdown_summary(
        comparison_df,
        previous_path,
        _failed_symbol_lines(rows, _FAILED_MARKDOWN_LIMIT),
        version_lines,
    )
    markdown_path = report_dir / f"{prefix}comparison_{ts}.md"
    markdown_path.write_text(markdown, encoding="utf-8")

    err_col = current_df.get("error")
    success = len(current_df[err_col.isna()]) if err_col is not None else len(current_df)

    result = {
        "summary_path": str(summary_path),
        "comparison_path": str(comparison_path),
        "markdown_path": str(markdown_path),
        "previous_path": str(previous_path) if previous_path else None,
        "success": int(success),
        "failed": int(failed),
        "total": int(len(targets)),
        # 同じ週の消えた回から引き継いだ銘柄の数と、失敗した銘柄（#2495）
        "resumed": int(resumed),
        "failed_symbols": _failed_symbol_lines(rows, _FAILED_RESULT_LIMIT),
        # この回のバックテストのコードの版と、wf_summary の版ごとの銘柄の数（#3922）
        "code_version": code_version,
        "code_version_counts": counts,
    }
    # 全部済んだ週の途中のファイルは消さず、済んだ印を残す。補完の回はこれを返す（#2950）
    _mark(lambda p, v: mark_done(p, v, target_set), progress_path, result)

    logger.info(
        "Walk-Forward比較レポート完了: "
        f"success={result['success']} failed={result['failed']} total={result['total']}"
    )
    logger.info(f"保存先: {result['comparison_path']}")
    return result
