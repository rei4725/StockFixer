"""月報の「Walk-Forward の市場ごとの内訳」の節（#2263）。

KPI サマリーの Net Return・Max Drawdown・Sharpe は jp と us をまとめた平均で、
銘柄の多い us に jp の値が隠れる。市場ごとの銘柄数と平均を1行ずつ書く。
値は reporting/monthly.py の run_monthly_report が KPI サマリーと同じ数え方で出す。
"""

from __future__ import annotations

from typing import Optional

from src.reporting.types import WfMarketKPI

WF_MARKET_SECTION = "## Walk-Forward の市場ごとの内訳"


def _pct(val: Optional[float]) -> str:
    return f"{val * 100:.2f}%" if val is not None else "N/A"


def _f2(val: Optional[float]) -> str:
    return f"{val:.2f}" if val is not None else "N/A"


def wf_market_lines(rows: Optional[list[WfMarketKPI]]) -> list[str]:
    """節の Markdown の行を返す（rows が None なら market の列なし）。"""
    lines = [WF_MARKET_SECTION, ""]
    if rows is None:
        return lines + ["市場の列なし", ""]
    if not rows:
        return lines + ["WF データなし", ""]
    return lines + [
        "| 市場 | 銘柄数 | Net Return | Max Drawdown | Sharpe Ratio |",
        "|---|---|---|---|---|",
        *(
            f"| {r.market} | {r.symbol_count or 'N/A'} | {_pct(r.net_return)} "
            f"| {_pct(r.max_drawdown)} | {_f2(r.sharpe_ratio)} |"
            for r in rows
        ),
        "",
    ]
