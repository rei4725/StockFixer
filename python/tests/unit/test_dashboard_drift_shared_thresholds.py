"""運用監視ダッシュボードのドリフト超過銘柄を、日次のドリフト検査と同じ物差しで数えること（#3028）。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.infrastructure.in_memory import InMemoryAnalyticsQuery
from src.reporting.dashboard import _section_drift, run_dashboard
from src.reporting.drift_thresholds import DriftThresholds, select_drifted_symbols


def _row(symbol: str, mae: float, hit: float, n: int = 20, **extra) -> dict:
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


def test_symbols_below_min_samples_are_not_counted():
    """サンプル数が下限に届かない銘柄は、線を超えていても数えない。"""
    df = pd.DataFrame(
        [
            _row("1111", 0.20, 0.10, n=3),
            _row("2222", 0.20, 0.10, n=9),
            _row("3333", 0.01, 0.60),
            _row("4444", 0.01, 0.60),
        ]
    )
    rows, count, selection = _section_drift(
        InMemoryAnalyticsQuery(drift=df), 20, thresholds=DriftThresholds()
    )
    assert count == 0
    assert rows == []
    assert selection is not None
    assert selection.n_evaluated == 2


def test_uniformly_high_mae_uses_median_scaled_threshold():
    """全銘柄の MAE が 0.02 を超える同じ水準でも、中央値に合わせた線で数え、全件にならない。"""
    df = pd.DataFrame(
        [_row(f"{1000 + i}", 0.03, 0.55) for i in range(5)] + [_row("9999", 0.06, 0.55)]
    )
    rows, count, selection = _section_drift(
        InMemoryAnalyticsQuery(drift=df), 20, thresholds=DriftThresholds()
    )
    assert count == 1
    assert [r[1] for r in rows] == ["9999"]
    assert selection is not None
    assert selection.mae_threshold == pytest.approx(0.045)


def test_stale_symbols_are_not_counted():
    """最後の予想が10日より古い銘柄は、線を超えていても数えない。"""
    df = pd.DataFrame(
        [
            _row("1111", 0.20, 0.10, last_predicted_at=_stamp(11)),
            _row("2222", 0.01, 0.60, last_predicted_at=_stamp(1)),
            _row("3333", 0.01, 0.60, last_predicted_at=_stamp(1)),
        ]
    )
    rows, count, selection = _section_drift(
        InMemoryAnalyticsQuery(drift=df), 20, thresholds=DriftThresholds()
    )
    assert count == 0
    assert rows == []
    assert selection is not None
    assert selection.n_evaluated == 2


def test_count_matches_select_drifted_symbols():
    """同じ表で、超過件数が select_drifted_symbols の triggered の件数と一致する。"""
    df = pd.DataFrame(
        [
            _row("1001", 0.010, 0.55),
            _row("1002", 0.012, 0.50),
            _row("1003", 0.030, 0.52),
            _row("1004", 0.011, 0.20),
            _row("1005", 0.050, 0.60, n=5),
            _row("1006", 0.009, 0.58),
        ]
    )
    thresholds = DriftThresholds()
    _, count, _ = _section_drift(InMemoryAnalyticsQuery(drift=df), 20, thresholds=thresholds)
    expected = select_drifted_symbols(df, thresholds)
    assert count == len(expected.triggered)
    assert count == 2


def test_reads_thresholds_from_shared_loader_when_not_given():
    """線を渡さなければ、日次の検査と同じ load_drift_thresholds() で読む。"""
    df = pd.DataFrame([_row("1111", 0.03, 0.55, n=5), _row("2222", 0.03, 0.55, n=5)])
    with patch(
        "src.reporting.dashboard.load_drift_thresholds",
        return_value=DriftThresholds(min_samples=3),
    ) as loader:
        _, _, selection = _section_drift(InMemoryAnalyticsQuery(drift=df), 20)
    loader.assert_called_once_with()
    assert selection is not None
    assert selection.n_evaluated == 2


def test_run_dashboard_header_shows_effective_thresholds(capsys):
    """見出しに固定の値ではなく実効の線と判定した銘柄数を出す。"""
    df = pd.DataFrame(
        [_row(f"{1000 + i}", 0.03, 0.55) for i in range(5)] + [_row("9999", 0.06, 0.55)]
    )
    with patch("src.reporting.dashboard._section_model_accuracy", return_value=[]), patch(
        "src.reporting.dashboard._section_paper_balance", return_value=[]
    ), patch("src.reporting.dashboard._section_paper_real_diff", return_value=[]), patch(
        "src.reporting.dashboard._section_monthly_kpi", return_value=[]
    ), patch(
        "src.reporting.dashboard.load_drift_thresholds", return_value=DriftThresholds()
    ):
        run_dashboard(
            recent_days=7,
            drift_n=20,
            analytics=InMemoryAnalyticsQuery(drift=df),
            paper_broker=MagicMock(),
        )
    out = capsys.readouterr().out
    assert "mean_abs_error >= 0.0450" in out
    assert "direction_accuracy <= 0.3500" in out
    assert "判定した銘柄数: 6" in out
    assert "閾値超過銘柄数: 1" in out
