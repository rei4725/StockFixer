"""運用監視ダッシュボードのドリフト状況が production の版の境で数えること（#2593）。"""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pandas as pd

from src.reporting.dashboard import _section_drift, run_dashboard

_BOUNDARY = datetime(2026, 12, 1, 6, 0, tzinfo=timezone.utc)


def _analytics() -> MagicMock:
    analytics = MagicMock()
    analytics.drift_summary.return_value = pd.DataFrame()
    return analytics


def test_section_drift_passes_boundary_as_since():
    analytics = _analytics()
    _section_drift(analytics, 20, drift_since=_BOUNDARY)
    analytics.drift_summary.assert_called_once_with(horizon=1, recent_n=20, since=_BOUNDARY)


def test_section_drift_passes_none_when_boundary_unknown():
    analytics = _analytics()
    _section_drift(analytics, 20)
    analytics.drift_summary.assert_called_once_with(horizon=1, recent_n=20, since=None)


@patch("src.reporting.dashboard._section_model_accuracy", return_value=[])
@patch("src.reporting.dashboard._section_paper_balance", return_value=[])
@patch("src.reporting.dashboard._section_paper_real_diff", return_value=[])
@patch("src.reporting.dashboard._section_monthly_kpi", return_value=[])
def test_run_dashboard_reaches_drift_summary_with_boundary(*_mocks):
    analytics = _analytics()
    run_dashboard(
        recent_days=7,
        drift_n=10,
        analytics=analytics,
        paper_broker=MagicMock(),
        drift_since=_BOUNDARY,
    )
    analytics.drift_summary.assert_called_once_with(horizon=1, recent_n=10, since=_BOUNDARY)


@patch("src.reporting.dashboard._section_model_accuracy", return_value=[])
@patch("src.reporting.dashboard._section_paper_balance", return_value=[])
@patch("src.reporting.dashboard._section_paper_real_diff", return_value=[])
@patch("src.reporting.dashboard._section_monthly_kpi", return_value=[])
def test_run_dashboard_without_boundary_calls_since_none(*_mocks):
    analytics = _analytics()
    run_dashboard(recent_days=7, drift_n=10, analytics=analytics, paper_broker=MagicMock())
    analytics.drift_summary.assert_called_once_with(horizon=1, recent_n=10, since=None)


def test_composition_root_reads_production_boundary():
    import run_dashboard as cli

    captured: dict = {}

    def _capture(**kwargs):
        captured.update(kwargs)

    with patch.object(cli, "run_dashboard", side_effect=_capture), patch(
        "src.orchestration.port_wiring.wire_ports"
    ), patch(
        "src.prediction.challenger_window.current_production_changed_at",
        return_value=_BOUNDARY,
    ), patch(
        "sys.argv", ["run_dashboard.py"]
    ):
        cli.main()

    assert captured.get("drift_since") == _BOUNDARY
