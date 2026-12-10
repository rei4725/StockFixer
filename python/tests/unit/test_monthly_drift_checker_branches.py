"""ユニットテスト: 月報の週次 Hit Rate の検査が落ちた枝と当週の無い枝（#2996）"""

from __future__ import annotations

from unittest.mock import patch

from src.infrastructure.in_memory import InMemoryAnalyticsQuery
from src.prediction.types import DriftMonitorResult
from src.reporting.monthly import save_monthly_report_to_file
from src.reporting.types import MonthlyReportSummary

_WEEKLY = "## 週次 Hit Rate トレンド"
_NO_DATA = "週次スナップショットデータなし（2 週分以上必要）"


def _summary() -> MonthlyReportSummary:
    return MonthlyReportSummary(
        generated_at="2026-12-01T00:00:00",
        target_month="2026-11",
        net_return=None,
        max_drawdown=None,
        sharpe_ratio=None,
        hit_rate=None,
        avg_slippage=None,
        wf_snapshot_file=None,
        symbol_count=None,
    )


def _write_report(tmp_path, drift_checker) -> str:
    with patch("src.reporting.monthly.get_results_dir", return_value=str(tmp_path)):
        path = save_monthly_report_to_file(
            _summary(), drift_checker=drift_checker, analytics=InMemoryAnalyticsQuery()
        )
    return open(path, encoding="utf-8").read()


def _weekly_section(text: str) -> str:
    start = text.index(_WEEKLY)
    end = text.index("## paper/real 乖離", start)
    return text[start:end]


def test_checker_raising_still_saves_report(tmp_path):
    def _raise():
        raise RuntimeError("snapshot read failed")

    with patch("src.reporting.monthly.logger") as mock_logger:
        text = _write_report(tmp_path, _raise)

    assert (tmp_path / "monthly" / "2026-11_report.md").exists()
    assert mock_logger.error.call_count == 1
    assert mock_logger.error.call_args.args[0].startswith("週次 Hit Rate ドリフト検査失敗")
    # ほかの節はいつもどおり、同じ順で書かれる
    kpi = text.index("## KPI サマリー")
    weekly = text.index(_WEEKLY)
    diff = text.index("## paper/real 乖離")
    drift = text.index("## ドリフト状況")
    assert kpi < weekly < diff < drift


def test_current_week_none_writes_no_data_line(tmp_path):
    drift = DriftMonitorResult(
        checked_at="2026-12-01T00:00:00",
        current_week=None,
        current_hit_rate=None,
        avg_hit_rate=None,
        drop_ratio=None,
        is_drifted=False,
        alert_weeks=4,
        alert_threshold=0.05,
    )

    text = _write_report(tmp_path, lambda: drift)

    section = _weekly_section(text)
    assert _NO_DATA in section
    assert "| 項目 | 値 |" not in section
    assert "| 当週 |" not in section
    assert "## KPI サマリー" in text
    assert "## ドリフト状況" in text
