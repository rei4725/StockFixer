"""週報の「前週比 Hit Rate 変化」を週の記録どうし（weeks[1] → weeks[0]）で比べるテスト（#2871）。"""

import unittest
from unittest.mock import patch

import pandas as pd

_WOW = "前週比 Hit Rate 変化"
_ALERT = "全体 Hit Rate が 3 週連続で低下しています"


def _accuracy_df(value: float) -> pd.DataFrame:
    """直近の窓の表。週の記録とは別の値を入れる。"""
    return pd.DataFrame(
        {
            "market": ["jp"],
            "symbol": ["7203"],
            "direction_accuracy": [value],
            "mean_abs_error": [0.012],
            "n_samples": [30],
        }
    )


def _snapshots(week_values: dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "week_start": list(week_values.keys()),
            "market": ["jp"] * len(week_values),
            "symbol": ["7203"] * len(week_values),
            "direction_accuracy": list(week_values.values()),
            "mean_abs_error": [0.02] * len(week_values),
            "n_samples": [10] * len(week_values),
        }
    )


def _send(accuracy_value: float, week_values: dict[str, float]) -> str:
    from src.reporting.discord.discord_utils import send_weekly_report

    with patch(
        "src.reporting.discord.webhook_sender.send_webhook_text", return_value=True
    ) as mock_send:
        sent = send_weekly_report(
            accuracy_df=_accuracy_df(accuracy_value),
            diff_summary={"tracked_count": 0},
            snapshots_df=_snapshots(week_values),
        )
    assert sent is True
    return "\n".join(call.args[0] for call in mock_send.call_args_list)


class TestWeeklyReportWeekOverWeek(unittest.TestCase):
    def test_compares_latest_two_snapshot_weeks_not_accuracy_df(self):
        """今の週の側は weeks[0] の記録で、accuracy_df の値は前週比に使わない"""
        text = _send(0.80, {"2026-11-23": 0.60, "2026-11-16": 0.50})
        self.assertIn(f"{_WOW}（比較週: 2026-11-16）", text)
        self.assertIn("50.0% → 60.0% (+10.0%)", text)
        self.assertNotIn("50.0% → 80.0%", text)
        # 要注意銘柄の一覧と全体平均は今のまま accuracy_df を使う
        self.assertIn("正解率=80.0%", text)
        self.assertIn("**全体平均正解率**: 80.0% (1銘柄)", text)

    def test_worsened_side_uses_snapshot_weeks(self):
        """悪化の側も weeks[1] → weeks[0] の差になる"""
        text = _send(0.90, {"2026-11-23": 0.40, "2026-11-16": 0.55})
        self.assertIn("55.0% → 40.0% (-15.0%)", text)
        self.assertNotIn("55.0% → 90.0%", text)

    def test_no_week_over_week_with_single_snapshot_week(self):
        """スナップショットが1週分だけなら前週比を出さない"""
        text = _send(0.80, {"2026-11-23": 0.60})
        self.assertNotIn(_WOW, text)

    def test_decline_alert_unchanged(self):
        """3週連続の低下の警告は今までどおり週の記録の平均で出す"""
        text = _send(0.90, {"2026-11-23": 0.50, "2026-11-16": 0.55, "2026-11-09": 0.60})
        self.assertIn(_ALERT, text)
        self.assertIn("(2026-11-23, 2026-11-16, 2026-11-09)", text)
        self.assertIn("55.0% → 50.0% (-5.0%)", text)


if __name__ == "__main__":
    unittest.main()
