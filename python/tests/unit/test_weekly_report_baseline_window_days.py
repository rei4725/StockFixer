"""週報の基準の行に、窓の日数と production の版の境を添えるテスト（#3007）。"""

import unittest
from unittest.mock import patch

import pandas as pd

_SINCE = "2026-12-07T16:00:03Z"

_FOUR_WEEK = {
    "direction_accuracy": 0.705,
    "majority_baseline_accuracy": 0.705,
    "predicted_up_rate": 1.0,
    "hit_rate_minus_majority": 0.0,
    "n_scored": 774,
    "by_market": {
        "jp": {
            "majority_baseline_accuracy": 0.663,
            "predicted_up_rate": 1.0,
            "hit_rate_minus_majority": 0.0,
        },
    },
}

_TEXT = "多数派の基準=70.5%, 予想の上げ率=100.0%, 基準差=+0.0%"
_SOURCE = " (results/accuracy/2026-12-09.json の production・1日先・four_week"
_MARKET = "• jp: 多数派の基準=66.3%, 予想の上げ率=100.0%, 基準差=+0.0%"


def _reports(window: dict, section_extra: dict) -> list[dict]:
    section = {"four_week": window, **section_extra}
    return [{"date": "2026-12-09", "models": {"production": {"1": section}}}]


def _send(accuracy_reports) -> list[str]:
    from src.reporting.discord.discord_utils import send_weekly_report

    accuracy_df = pd.DataFrame(
        {
            "market": ["jp"],
            "symbol": ["7203"],
            "direction_accuracy": [0.8],
            "mean_abs_error": [0.01],
            "n_samples": [30],
        }
    )
    with patch(
        "src.reporting.discord.webhook_sender.send_webhook_text", return_value=True
    ) as mock_send:
        send_weekly_report(
            accuracy_df=accuracy_df,
            diff_summary={"tracked_count": 0},
            snapshots_df=pd.DataFrame(),
            accuracy_reports=accuracy_reports,
        )
    return "\n".join(call.args[0] for call in mock_send.call_args_list).splitlines()


def _baseline_line(lines: list[str]) -> str:
    idx = next(i for i, line in enumerate(lines) if "全体平均正解率" in line)
    return lines[idx + 1]


class TestWeeklyBaselineWindowDays(unittest.TestCase):
    def test_days_and_version_since(self):
        """n_days と version_since があれば、全体と市場の基準の行に版の境と日数を添える"""
        lines = _send(_reports({**_FOUR_WEEK, "n_days": 1}, {"version_since": _SINCE}))
        self.assertEqual(_baseline_line(lines), f"{_TEXT}{_SOURCE}、版の境 {_SINCE} から 1日)")
        self.assertIn(f"{_MARKET} (版の境 {_SINCE} から 1日)", lines)

    def test_days_only_when_version_since_missing_or_none(self):
        """version_since が無い・None なら版の境を書かず日数だけ"""
        for extra in ({}, {"version_since": None}):
            lines = _send(_reports({**_FOUR_WEEK, "n_days": 20}, extra))
            self.assertEqual(_baseline_line(lines), f"{_TEXT}{_SOURCE}、20日)")
            self.assertIn(f"{_MARKET} (20日)", lines)

    def test_unchanged_without_n_days(self):
        """n_days が無ければ今と同じ文（版の境があっても添えない）"""
        for extra in ({}, {"version_since": _SINCE}):
            lines = _send(_reports(dict(_FOUR_WEEK), extra))
            self.assertEqual(_baseline_line(lines), f"{_TEXT}{_SOURCE})")
            self.assertIn(_MARKET, lines)


if __name__ == "__main__":
    unittest.main()
