"""運用監視ダッシュボードのドリフト状況で、判定0銘柄の回を「判定していない」と書き分けるテスト（#3434）。

語は月報（#3420）と週報（#3404）にそろえる。
"""

from __future__ import annotations

import io
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from typing import Optional
from unittest.mock import MagicMock, patch

import pandas as pd

from src.infrastructure.in_memory import InMemoryAnalyticsQuery
from src.reporting.dashboard import run_dashboard
from src.reporting.drift_thresholds import DriftThresholds

_SINCE = datetime(2026, 12, 7, 16, 0, 3, tzinfo=timezone.utc)


def _row(symbol: str, mae: float, hit: float, n: int, **extra) -> dict:
    return {
        "market": "jp",
        "symbol": symbol,
        "mean_abs_error": mae,
        "direction_accuracy": hit,
        "n_samples": n,
        **extra,
    }


def _stamp(days_ago: int) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days_ago)).strftime("%Y%m%d_%H%M%S")


def _drift_lines(df: pd.DataFrame, since: Optional[datetime] = _SINCE) -> list[str]:
    """run_dashboard を流し、ドリフト状況の節の行だけを返す。"""
    with patch("src.reporting.dashboard._section_model_accuracy", return_value=[]), patch(
        "src.reporting.dashboard._section_paper_balance", return_value=[]
    ), patch("src.reporting.dashboard._section_paper_real_diff", return_value=[]), patch(
        "src.reporting.dashboard._section_monthly_kpi", return_value=[]
    ), patch(
        "src.reporting.dashboard.load_drift_thresholds", return_value=DriftThresholds()
    ):
        buf = io.StringIO()
        with redirect_stdout(buf):
            run_dashboard(
                recent_days=7,
                drift_n=20,
                analytics=InMemoryAnalyticsQuery(drift=df),
                paper_broker=MagicMock(),
                drift_since=since,
            )
    lines = buf.getvalue().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("--- [2]"))
    end = next(i for i, line in enumerate(lines) if line.startswith("--- [3]"))
    return lines[start:end]


def test_no_rows_after_boundary_says_not_evaluated():
    """境の後の採点の表が空の回は、理由の1行と N/A を出し、閾値超過なしと書かない。"""
    lines = _drift_lines(pd.DataFrame())
    assert "  閾値超過なし" not in lines
    assert (
        "  判定していない: 0銘柄（版の境 2026-12-07T16:00:03+00:00 の後の採点の行が無い。"
        "最小サンプル数 10 に届かない 0 銘柄）"
    ) in lines
    assert "  閾値超過銘柄数: N/A" in lines


def test_stale_only_says_not_evaluated():
    """最後の予想が古い銘柄を外して空になる回も、判定していないと書き、N/A を出す。"""
    df = pd.DataFrame(
        [_row(f"J{i}", 0.20, 0.10, n=30, last_predicted_at=_stamp(11)) for i in range(3)]
    )
    lines = _drift_lines(df)
    assert "  閾値超過なし" not in lines
    assert (
        "  判定していない: 0銘柄（版の境 2026-12-07T16:00:03+00:00 の後の"
        "採点の銘柄はどれも最後の予想が窓より古い。最小サンプル数 10 に届かない 0 銘柄）"
    ) in lines
    assert "  閾値超過銘柄数: N/A" in lines


def test_all_below_min_samples_says_not_evaluated():
    """全銘柄が最小サンプル数に届かない回は、下限の値と届かない銘柄の数を出し、N/A にする。"""
    df = pd.DataFrame([_row(f"J{i}", 0.20, 0.10, n=3) for i in range(4)])
    lines = _drift_lines(df)
    assert "  閾値超過なし" not in lines
    assert (
        "  判定していない: 0銘柄（版の境 2026-12-07T16:00:03+00:00 の後の採点が"
        "最小サンプル数 10 に届かない 4 銘柄）"
    ) in lines
    assert "  閾値超過銘柄数: N/A" in lines
    assert not any(line.startswith("  判定した銘柄数") for line in lines)


def test_unknown_boundary_says_unknown():
    """境が None なら「境不明」と書く。"""
    df = pd.DataFrame([_row(f"J{i}", 0.20, 0.10, n=3) for i in range(2)])
    lines = _drift_lines(df, since=None)
    assert "  判定していない: 0銘柄（境不明。採点が最小サンプル数 10 に届かない 2 銘柄）" in lines


def test_evaluated_without_exceed_still_says_no_exceed():
    """1銘柄以上を判定して超過が0の回は、今と同じく閾値超過なしを出す。"""
    df = pd.DataFrame([_row("A", 0.01, 0.60, n=20), _row("B", 0.20, 0.10, n=3)])
    lines = _drift_lines(df)
    assert "  判定した銘柄数: 1" in lines
    assert "  閾値超過なし" in lines
    assert not any("判定していない" in line for line in lines)
    assert "  閾値超過銘柄数: N/A" not in lines
