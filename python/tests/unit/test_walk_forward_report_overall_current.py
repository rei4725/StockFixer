"""ユニットテスト: 前の回のある比較表でも全体平均（current）の節が出ること（#2308）"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.backtest.walk_forward_report import _build_comparison, _to_markdown_summary


def _current_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "market": ["us", "us", "jp"],
            "symbol": ["AAPL", "MSFT", "7203"],
            "total_return": [0.10, 0.04, -0.02],
            "sharpe_ratio": [1.2, 0.6, -0.3],
            "max_drawdown": [-0.05, -0.08, -0.11],
            "cost_impact_return": [-0.01, -0.02, -0.03],
        }
    )


def _prev_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "market": ["us", "us", "jp"],
            "symbol": ["AAPL", "MSFT", "7203"],
            "total_return": [0.50, 0.50, 0.50],
            "sharpe_ratio": [3.0, 3.0, 3.0],
            "max_drawdown": [-0.50, -0.50, -0.50],
            "cost_impact_return": [-0.50, -0.50, -0.50],
        }
    )


def _overall_lines(markdown: str) -> list[str]:
    lines = markdown.split("\n")
    start = lines.index("## 全体平均（current）")
    body: list[str] = []
    for line in lines[start + 2 :]:
        if not line:
            break
        body.append(line)
    return body


def test_overall_current_section_appears_with_previous_snapshot():
    comparison = _build_comparison(_current_df(), _prev_df())
    markdown = _to_markdown_summary(comparison, Path("wf_summary_prev.csv"))

    assert "## 全体平均（current）" in markdown
    cur = _current_df()
    expected = [
        f"- total_return: {cur['total_return'].mean():.6f}",
        f"- sharpe_ratio: {cur['sharpe_ratio'].mean():.6f}",
        f"- max_drawdown: {cur['max_drawdown'].mean():.6f}",
        f"- cost_impact_return: {cur['cost_impact_return'].mean():.6f}",
    ]
    assert _overall_lines(markdown) == expected


def test_overall_current_section_same_without_previous_snapshot():
    comparison = _build_comparison(_current_df(), None)
    markdown = _to_markdown_summary(comparison, None)

    cur = _current_df()
    expected = [
        f"- total_return: {cur['total_return'].mean():.6f}",
        f"- sharpe_ratio: {cur['sharpe_ratio'].mean():.6f}",
        f"- max_drawdown: {cur['max_drawdown'].mean():.6f}",
        f"- cost_impact_return: {cur['cost_impact_return'].mean():.6f}",
    ]
    assert _overall_lines(markdown) == expected


def test_overall_current_section_skips_missing_metric_with_previous():
    cur = _current_df().drop(columns=["cost_impact_return"])
    prev = _prev_df().drop(columns=["cost_impact_return"])
    markdown = _to_markdown_summary(_build_comparison(cur, prev), Path("p.csv"))

    body = _overall_lines(markdown)
    assert [line.split(":")[0] for line in body] == [
        "- total_return",
        "- sharpe_ratio",
        "- max_drawdown",
    ]
