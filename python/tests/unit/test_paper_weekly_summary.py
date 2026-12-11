"""紙の売買の週の成績の知らせ（#3011）のテスト。"""

import json
import os
import tempfile
import unittest
from unittest.mock import patch

_WEEK = {
    "week": "2026-W49",
    "start": "2026-11-30",
    "end": "2026-12-04",
    "initial_balance": 1000000.0,
    "markets": {
        "jp": {
            "weekly_return": 0.000123,
            "benchmark_ticker": "1306.T",
            "benchmark_return": 0.024415,
            "excess_return": -0.000085,
            "exposure": 0.008511,
            "fills": 2,
            "partial_week": False,
            "missing_week_end_close": [],
            "split_fetch_failed": [],
        },
        "us": {
            "weekly_return": 0.0123,
            "benchmark_ticker": "SPY",
            "benchmark_return": 0.01,
            "excess_return": 0.0045,
            "exposure": 0.78,
            "fills": 5,
            "partial_week": True,
            "missing_week_end_close": ["AAPL"],
            "split_fetch_failed": ["MSFT", "NVDA"],
        },
    },
}


class TestFormatPaperWeeklySummary(unittest.TestCase):
    """dict から1通の文を組むこと"""

    def test_lists_excess_and_fills_per_market(self):
        from src.reporting.paper_weekly_summary import format_paper_weekly_summary

        text = format_paper_weekly_summary(_WEEK)
        self.assertIn("2026-W49", text)
        self.assertIn("【jp】", text)
        self.assertIn("【us】", text)
        self.assertIn("超過 -0.01%", text)
        self.assertIn("超過 +0.45%", text)
        self.assertIn("約定 2件", text)
        self.assertIn("約定 5件", text)
        self.assertIn("ベンチマーク 1306.T +2.44%", text)
        self.assertIn("投資比率 78.00%", text)
        self.assertIn("部分の週 はい", text)
        self.assertIn("分割の取れない銘柄 2", text)
        self.assertIn("週末の終値の無い銘柄 1", text)

    def test_null_is_not_written_as_zero(self):
        from src.reporting.paper_weekly_summary import format_paper_weekly_summary

        data = {
            "week": "2026-W50",
            "start": "2026-12-07",
            "end": "2026-12-11",
            "markets": {
                "jp": {
                    "weekly_return": None,
                    "benchmark_ticker": "1306.T",
                    "benchmark_return": None,
                    "excess_return": None,
                    "exposure": None,
                    "fills": None,
                    "partial_week": False,
                    "missing_week_end_close": None,
                    "split_fetch_failed": None,
                }
            },
        }
        text = format_paper_weekly_summary(data)
        self.assertNotIn("0.00%", text)
        self.assertNotIn("0件", text)
        self.assertIn("週 -", text)
        self.assertIn("超過 -", text)
        self.assertIn("投資比率 -", text)
        self.assertIn("約定 -", text)

    def test_no_market_rows(self):
        from src.reporting.paper_weekly_summary import format_paper_weekly_summary

        base = {"week": "2026-W50", "start": "2026-12-07", "end": "2026-12-11"}
        for data in ({**base, "markets": {}}, base):
            with self.subTest(markets="markets" in data):
                lines = format_paper_weekly_summary(data).split("\n")
                self.assertEqual(lines[1], "市場の行なし")
                self.assertEqual(len(lines), 2)
                self.assertFalse(any(line.startswith("【") for line in lines))

    def test_missing_week_and_dates(self):
        from src.reporting.paper_weekly_summary import format_paper_weekly_summary

        text = format_paper_weekly_summary({"markets": {}})
        self.assertEqual(text.split("\n")[0], "📊 紙の売買の週の成績 -（-〜-）")

    def test_null_market_row(self):
        from src.reporting.paper_weekly_summary import format_paper_weekly_summary

        text = format_paper_weekly_summary(
            {
                "week": "2026-W50",
                "start": "2026-12-07",
                "end": "2026-12-11",
                "markets": {"jp": None},
            }
        )
        lines = text.split("\n")
        self.assertEqual(
            lines[1],
            "【jp】週 -｜ベンチマーク - -｜超過 -｜投資比率 -｜約定 -",
        )
        self.assertEqual(
            lines[2],
            "　部分の週 -｜分割の取れない銘柄 -｜週末の終値の無い銘柄 -",
        )
        self.assertNotIn("0.00%", text)
        self.assertNotIn("0件", text)

    def test_missing_benchmark_ticker(self):
        from src.reporting.paper_weekly_summary import format_paper_weekly_summary

        row = dict(_WEEK["markets"]["jp"])
        for ticker in (None, ""):
            with self.subTest(ticker=ticker):
                case = dict(row)
                if ticker is None:
                    del case["benchmark_ticker"]
                else:
                    case["benchmark_ticker"] = ticker
                text = format_paper_weekly_summary({**_WEEK, "markets": {"jp": case}})
                self.assertIn("ベンチマーク - +2.44%", text)

    def test_partial_week_null(self):
        from src.reporting.paper_weekly_summary import format_paper_weekly_summary

        row = {**_WEEK["markets"]["jp"], "partial_week": None}
        text = format_paper_weekly_summary({**_WEEK, "markets": {"jp": row}})
        self.assertIn("部分の週 -", text)
        self.assertNotIn("はい", text)
        self.assertNotIn("いいえ", text)


class TestJobSendsWeeklySummary(unittest.TestCase):
    """週の道が、書けた回だけ成績の知らせを1通送ること"""

    def test_sends_once_when_path_returned(self):
        from src.orchestration.jobs.weekly import run_weekly_paper_results

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "2026-W49.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(_WEEK, f)
            with patch(
                "src.trading.paper_equity.write_paper_weekly_results", return_value=path
            ), patch("src.reporting.discord.discord_utils.send_webhook_text") as mock_send:
                self.assertTrue(run_weekly_paper_results())
        mock_send.assert_called_once()
        text = mock_send.call_args[0][0]
        self.assertIn("超過 -0.01%", text)
        self.assertIn("超過 +0.45%", text)
        self.assertIn("約定 2件", text)
        self.assertIn("約定 5件", text)

    def test_no_orders_sends_nothing(self):
        from src.orchestration.jobs.weekly import run_weekly_paper_results

        with patch("src.trading.paper_equity.write_paper_weekly_results", return_value=None), patch(
            "src.reporting.discord.discord_utils.send_webhook_text"
        ) as mock_send:
            self.assertTrue(run_weekly_paper_results())
        mock_send.assert_not_called()

    def test_read_failure_keeps_true(self):
        from src.orchestration.jobs.weekly import run_weekly_paper_results

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "missing.json")
            with patch(
                "src.trading.paper_equity.write_paper_weekly_results", return_value=path
            ), patch(
                "src.reporting.discord.discord_utils.send_webhook_text"
            ) as mock_send, self.assertLogs(
                "src.orchestration.jobs.weekly", level="ERROR"
            ):
                self.assertTrue(run_weekly_paper_results())
        mock_send.assert_not_called()

    def test_send_failure_keeps_true(self):
        from src.orchestration.jobs.weekly import run_weekly_paper_results

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "2026-W49.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(_WEEK, f)
            with patch(
                "src.trading.paper_equity.write_paper_weekly_results", return_value=path
            ), patch(
                "src.reporting.discord.discord_utils.send_webhook_text",
                side_effect=RuntimeError("y"),
            ) as mock_send, self.assertLogs(
                "src.orchestration.jobs.weekly", level="ERROR"
            ):
                self.assertTrue(run_weekly_paper_results())
        mock_send.assert_called_once()


if __name__ == "__main__":
    unittest.main()
