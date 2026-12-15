"""pre_close_alert_service の _run_date と _skip_lines を直に確かめるテスト（#3350）"""

from datetime import date

import pytest

from src.trading.pre_close_alert_service import (
    PreCloseEvaluation,
    SkipReason,
    _run_date,
    _skip_lines,
)

NOW = "2026-12-15 15:00 JST"


class TestRunDate:
    def test_reads_compact_timestamp(self):
        assert _run_date("20261021_073000") == date(2026, 10, 21)

    @pytest.mark.parametrize("predicted_at", ["2026-10-21T07:30:00", "2026-10-21"])
    def test_reads_iso_format(self, predicted_at):
        assert _run_date(predicted_at) == date(2026, 10, 21)

    @pytest.mark.parametrize("predicted_at", ["abc", ""])
    def test_returns_none_when_unreadable(self, predicted_at):
        assert _run_date(predicted_at) is None


class TestSkipLines:
    def test_no_prediction_run(self):
        lines = _skip_lines(
            NOW,
            PreCloseEvaluation(alerts=[], skip_reason=SkipReason.NO_PREDICTION_RUN),
        )
        assert lines == [
            f"時刻: {NOW}",
            "⚠️ production の予想の回が無いため、引け前アラートを出せない（朝の予想が保存されていない）",
        ]

    def test_stale_prediction_run_includes_predicted_at(self):
        lines = _skip_lines(
            NOW,
            PreCloseEvaluation(
                alerts=[],
                skip_reason=SkipReason.STALE_PREDICTION_RUN,
                predicted_at="20261210_073000",
            ),
        )
        assert lines == [
            f"時刻: {NOW}",
            "⚠️ production の予想の回が古い（20261210_073000）ため、"
            "引け前アラートを出せない（朝の予想が止まっている）",
        ]

    def test_mode_unsupported(self):
        lines = _skip_lines(
            NOW,
            PreCloseEvaluation(alerts=[], skip_reason=SkipReason.MODE_UNSUPPORTED),
        )
        assert lines == [f"時刻: {NOW}", "この発注のモードでは引け前アラートを出さない"]

    def test_no_positions(self):
        lines = _skip_lines(
            NOW,
            PreCloseEvaluation(alerts=[], skip_reason=SkipReason.NO_POSITIONS),
        )
        assert lines == [f"時刻: {NOW}", "保有ポジションなし"]

    def test_none_reason_falls_back_to_no_positions(self):
        lines = _skip_lines(NOW, PreCloseEvaluation(alerts=[], skip_reason=None))
        assert lines == [f"時刻: {NOW}", "保有ポジションなし"]
