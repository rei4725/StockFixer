"""週報の全体平均正解率の下に、採点の JSON の多数派の基準の行を足すテスト（#2403）。"""

import unittest
from unittest.mock import patch

import pandas as pd


def _accuracy_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "market": ["jp", "us"],
            "symbol": ["7203", "AAPL"],
            "direction_accuracy": [0.80, 0.76],
            "mean_abs_error": [0.012, 0.015],
            "n_samples": [30, 30],
        }
    )


def _report(day: str, four_week) -> dict:
    section: dict = {"direction_accuracy": 0.782, "predicted_up_rate": 1.0}
    if four_week is not None:
        section["four_week"] = four_week
    return {"date": day, "models": {"production": {"1": section}}}


_FOUR_WEEK = {
    "direction_accuracy": 0.705,
    "majority_baseline_accuracy": 0.705,
    "predicted_up_rate": 1.0,
    "hit_rate_minus_majority": 0.0,
    "n_scored": 1200,
}


def _send(accuracy_reports=None, **extra) -> str:
    from src.reporting.discord.discord_utils import send_weekly_report

    with patch(
        "src.reporting.discord.webhook_sender.send_webhook_text", return_value=True
    ) as mock_send:
        kwargs = {}
        if accuracy_reports is not None:
            kwargs["accuracy_reports"] = accuracy_reports
        kwargs.update(extra)
        send_weekly_report(
            accuracy_df=_accuracy_df(),
            diff_summary={"tracked_count": 0},
            snapshots_df=pd.DataFrame(),
            **kwargs,
        )
    return "\n".join(call.args[0] for call in mock_send.call_args_list)


class TestWeeklyReportMajorityBaseline(unittest.TestCase):
    def test_baseline_line_from_latest_json(self):
        """最新の JSON の production・1日先の four_week から基準の行と日付を出す"""
        reports = [
            _report("2026-11-27", {**_FOUR_WEEK, "majority_baseline_accuracy": 0.6}),
            _report("2026-11-30", _FOUR_WEEK),
        ]
        text = _send(reports)
        lines = text.splitlines()
        idx = next(i for i, line in enumerate(lines) if "全体平均正解率" in line)
        baseline = lines[idx + 1]
        self.assertIn("多数派の基準=70.5%", baseline)
        self.assertIn("予想の上げ率=100.0%", baseline)
        self.assertIn("基準差=+0.0%", baseline)
        self.assertIn("2026-11-30", baseline)
        self.assertIn("four_week", baseline)
        self.assertNotIn("60.0%", text)

    def test_no_line_when_reports_missing(self):
        """JSON が無い・four_week が無い・値が null なら行を出さず、文は直す前と同じ"""
        base = _send()
        self.assertEqual(_send([]), base)
        self.assertEqual(_send([_report("2026-11-30", None)]), base)
        null_window = {**_FOUR_WEEK, "majority_baseline_accuracy": None}
        self.assertEqual(_send([_report("2026-11-30", null_window)]), base)
        no_key = {k: v for k, v in _FOUR_WEEK.items() if k != "hit_rate_minus_majority"}
        self.assertEqual(_send([_report("2026-11-30", no_key)]), base)
        self.assertEqual(_send([{"date": "2026-11-30", "models": {}}]), base)
        self.assertNotIn("多数派の基準", base)


if __name__ == "__main__":
    unittest.main()
