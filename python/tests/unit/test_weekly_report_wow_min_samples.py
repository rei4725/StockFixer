"""週報の前週比の改善・悪化の上位を、両週とも件数が下限に届く銘柄だけで並べるテスト（#3607）。"""

import unittest
from unittest.mock import patch

import pandas as pd

_WOW = "前週比 Hit Rate 変化"


def _accuracy_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "market": ["jp"],
            "symbol": ["7203"],
            "direction_accuracy": [0.60],
            "mean_abs_error": [0.012],
            "n_samples": [30],
        }
    )


def _snapshots(rows: list[tuple[str, str, float, int, float, int]]) -> pd.DataFrame:
    """(market, symbol, 前週の正解率, 前週の N, 今週の正解率, 今週の N) から2週分の記録を作る。"""
    records = []
    for market, symbol, prev_acc, prev_n, acc, n in rows:
        records.append(
            {
                "week_start": "2026-11-23",
                "market": market,
                "symbol": symbol,
                "direction_accuracy": acc,
                "mean_abs_error": 0.02,
                "n_samples": n,
            }
        )
        records.append(
            {
                "week_start": "2026-11-16",
                "market": market,
                "symbol": symbol,
                "direction_accuracy": prev_acc,
                "mean_abs_error": 0.02,
                "n_samples": prev_n,
            }
        )
    return pd.DataFrame(records)


def _send(snapshots_df: pd.DataFrame) -> str:
    from src.reporting.discord.discord_utils import send_weekly_report

    with patch(
        "src.reporting.discord.webhook_sender.send_webhook_text", return_value=True
    ) as mock_send:
        sent = send_weekly_report(
            accuracy_df=_accuracy_df(),
            diff_summary={"tracked_count": 0},
            snapshots_df=snapshots_df,
        )
    assert sent is True
    return "\n".join(call.args[0] for call in mock_send.call_args_list)


class TestWeeklyReportWeekOverWeekMinSamples(unittest.TestCase):
    def test_thin_symbol_excluded_from_top_and_counted(self):
        """片方の週の件数が下限より少ない銘柄は、差が最大・最小でも上位に出ず、外した数を書く"""
        text = _send(
            _snapshots(
                [
                    # 今週1件だけで +100%・前週1件だけで -100% の差を持つ薄い銘柄
                    ("jp", "1001", 0.0, 5, 1.0, 1),
                    ("jp", "1002", 1.0, 1, 0.0, 5),
                    ("jp", "7203", 0.40, 5, 0.60, 5),
                    ("us", "AAPL", 0.80, 5, 0.60, 4),
                ]
            )
        )
        self.assertIn(_WOW, text)
        self.assertNotIn("jp/1001", text)
        self.assertNotIn("jp/1002", text)
        self.assertIn("jp/7203", text)
        self.assertIn("us/AAPL", text)
        self.assertIn("下限 3 件に届かず外した銘柄: 2", text)

    def test_top_rows_show_both_weeks_n(self):
        """上位の行に両週の N を書く"""
        text = _send(_snapshots([("jp", "7203", 0.40, 5, 0.60, 4)]))
        line = next(
            line for line in text.splitlines() if "jp/7203" in line and "40.0% → 60.0%" in line
        )
        self.assertIn("N=5→4", line)

    def test_no_top_when_all_below_min_samples(self):
        """全銘柄が下限に届かない週は上位を並べず、その旨の1行を出す"""
        text = _send(
            _snapshots(
                [
                    ("jp", "7203", 0.0, 2, 1.0, 2),
                    ("us", "AAPL", 1.0, 5, 0.0, 1),
                ]
            )
        )
        self.assertIn(_WOW, text)
        self.assertNotIn("改善上位", text)
        self.assertNotIn("悪化上位", text)
        self.assertIn("両週とも件数が下限 3 件に届く銘柄が無く、上位を並べない（2銘柄）", text)


if __name__ == "__main__":
    unittest.main()
