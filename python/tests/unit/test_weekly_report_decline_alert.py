"""週報の「全体 Hit Rate が3週連続で低下」の警告の行の分かれ目を固定するテスト（#2430）。"""

import unittest
from unittest.mock import patch

import pandas as pd

_ALERT = "全体 Hit Rate が 3 週連続で低下しています"


def _accuracy_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "market": ["jp", "us"],
            "symbol": ["7203", "AAPL"],
            "direction_accuracy": [0.55, 0.50],
            "mean_abs_error": [0.012, 0.015],
            "n_samples": [30, 30],
        }
    )


def _snapshots(week_means: dict[str, float]) -> pd.DataFrame:
    """週ごとに2銘柄を置き、その平均が week_means の値になるスナップショットを作る。"""
    rows = []
    for week, mean in week_means.items():
        rows.append(
            {
                "week_start": week,
                "market": "jp",
                "symbol": "7203",
                "direction_accuracy": mean + 0.05,
            }
        )
        rows.append(
            {
                "week_start": week,
                "market": "us",
                "symbol": "AAPL",
                "direction_accuracy": mean - 0.05,
            }
        )
    return pd.DataFrame(rows)


def _send(week_means: dict[str, float]) -> str:
    from src.reporting.discord.discord_utils import send_weekly_report

    with patch(
        "src.reporting.discord.webhook_sender.send_webhook_text", return_value=True
    ) as mock_send:
        sent = send_weekly_report(
            accuracy_df=_accuracy_df(),
            diff_summary={"tracked_count": 0},
            snapshots_df=_snapshots(week_means),
        )
    assert sent is True
    return "\n".join(call.args[0] for call in mock_send.call_args_list)


class TestWeeklyReportDeclineAlert(unittest.TestCase):
    def test_alert_when_three_weeks_decline(self):
        """古い順に 0.60・0.55・0.50 なら警告の行を出し、週を新しい順に並べる"""
        text = _send({"2026-11-09": 0.60, "2026-11-16": 0.55, "2026-11-23": 0.50})
        self.assertIn(_ALERT, text)
        line = next(line for line in text.splitlines() if _ALERT in line)
        self.assertIn("アラート", line)
        self.assertIn("(2026-11-23, 2026-11-16, 2026-11-09)", line)

    def test_no_alert_when_not_monotonic(self):
        """古い順に 0.60・0.50・0.55（直近で戻った）なら出さない"""
        text = _send({"2026-11-09": 0.60, "2026-11-16": 0.50, "2026-11-23": 0.55})
        self.assertNotIn(_ALERT, text)

    def test_no_alert_with_only_two_weeks(self):
        """2週だけなら下がっていても出さない"""
        text = _send({"2026-11-16": 0.60, "2026-11-23": 0.50})
        self.assertNotIn(_ALERT, text)

    def test_no_alert_when_flat(self):
        """同じ値が続く（下がっていない）週があれば出さない"""
        text = _send({"2026-11-09": 0.60, "2026-11-16": 0.55, "2026-11-23": 0.55})
        self.assertNotIn(_ALERT, text)

    def test_only_latest_three_weeks_count(self):
        """4週あるとき、直近3週だけを見る（古い週の上げ下げは問わない）"""
        declining = _send(
            {"2026-11-02": 0.40, "2026-11-09": 0.60, "2026-11-16": 0.55, "2026-11-23": 0.50}
        )
        self.assertIn("(2026-11-23, 2026-11-16, 2026-11-09)", declining)
        rising_last = _send(
            {"2026-11-02": 0.70, "2026-11-09": 0.60, "2026-11-16": 0.50, "2026-11-23": 0.55}
        )
        self.assertNotIn(_ALERT, rising_last)

    def test_no_alert_when_drop_ratio_below_threshold(self):
        """3週続けて下がっても、下げの割合が DRIFT_ALERT_THRESHOLD 未満なら出さない（#3405）"""
        text = _send({"2026-11-09": 0.520, "2026-11-16": 0.519, "2026-11-23": 0.518})
        self.assertNotIn(_ALERT, text)

    def test_alert_line_has_three_values_and_drop_ratio(self):
        """下げの割合が線以上なら、警告の行に3週の値（古い順）と下げの割合を書く（#3405）"""
        text = _send({"2026-11-09": 0.56, "2026-11-16": 0.53, "2026-11-23": 0.50})
        line = next(line for line in text.splitlines() if _ALERT in line)
        self.assertIn("56.0% → 53.0% → 50.0%", line)
        # (0.56 - 0.50) / 0.56 = 0.1071...
        self.assertIn("下げの割合 10.7%", line)
        self.assertIn("線 5.0%", line)


def _weighted_snapshots(weeks: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """週ごとに 5件の銘柄 A と 1件の銘柄 B を置く（値は A・B の正解率）。"""
    rows = []
    for week, (acc_a, acc_b) in weeks.items():
        rows.append(
            {
                "week_start": week,
                "market": "jp",
                "symbol": "A",
                "direction_accuracy": acc_a,
                "n_samples": 5,
            }
        )
        rows.append(
            {
                "week_start": week,
                "market": "jp",
                "symbol": "B",
                "direction_accuracy": acc_b,
                "n_samples": 1,
            }
        )
    return pd.DataFrame(rows)


def _send_snapshots(snapshots: pd.DataFrame) -> str:
    from src.reporting.discord.discord_utils import send_weekly_report

    with patch(
        "src.reporting.discord.webhook_sender.send_webhook_text", return_value=True
    ) as mock_send:
        sent = send_weekly_report(
            accuracy_df=_accuracy_df(),
            diff_summary={"tracked_count": 0},
            snapshots_df=snapshots,
        )
    assert sent is True
    return "\n".join(call.args[0] for call in mock_send.call_args_list)


class TestWeeklyReportDeclineAlertWeighted(unittest.TestCase):
    """週の平均を件数で重み付けする（#3623）"""

    def test_no_alert_when_only_simple_mean_declines(self):
        # 単純平均 0.70 → 0.50 → 0.35、件数の重み 0.567 → 0.567 → 0.583
        snaps = _weighted_snapshots(
            {"2026-11-09": (0.5, 0.9), "2026-11-16": (0.6, 0.4), "2026-11-23": (0.7, 0.0)}
        )
        self.assertNotIn(_ALERT, _send_snapshots(snaps))

    def test_alert_when_only_weighted_mean_declines(self):
        # 単純平均 0.35 → 0.50 → 0.70、件数の重み 0.583 → 0.567 → 0.500
        snaps = _weighted_snapshots(
            {"2026-11-09": (0.7, 0.0), "2026-11-16": (0.6, 0.4), "2026-11-23": (0.4, 1.0)}
        )
        text = _send_snapshots(snaps)
        line = next(line for line in text.splitlines() if _ALERT in line)
        self.assertIn("58.3% → 56.7% → 50.0%", line)


if __name__ == "__main__":
    unittest.main()
