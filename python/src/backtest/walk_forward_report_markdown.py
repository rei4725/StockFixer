"""
Walk-Forward 比較レポートの md の組み立て（#3946）

walk_forward_report.py から、比べの表を md の文字列にする処理を分けた。
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd


def _numeric_mean(df: pd.DataFrame, columns: list[str]) -> dict[str, Any]:
    available = [c for c in columns if c in df.columns]
    if not available:
        return {}
    work = df[available].copy()
    for col in work.columns:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    return {str(k): v for k, v in work.mean().to_dict().items()}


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
