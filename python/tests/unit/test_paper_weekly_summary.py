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
            "　部分の週 -｜分割の取れない銘柄 -｜週末の終値の無い銘柄 -｜記録待ちの分割の銘柄 -",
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


class TestPendingSplitCount(unittest.TestCase):
    """2行目の末に記録待ちの分割の銘柄の数を書くこと（#3317）"""

    def test_pending_split_step_count_written(self):
        from src.reporting.paper_weekly_summary import format_paper_weekly_summary

        row = {**_WEEK["markets"]["jp"], "pending_split_step": ["7203", "6758"]}
        lines = format_paper_weekly_summary({**_WEEK, "markets": {"jp": row}}).split("\n")
        self.assertEqual(
            lines[2],
            "　部分の週 いいえ｜分割の取れない銘柄 0｜週末の終値の無い銘柄 0"
            "｜記録待ちの分割の銘柄 2",
        )

    def test_empty_list_is_zero(self):
        from src.reporting.paper_weekly_summary import format_paper_weekly_summary

        row = {**_WEEK["markets"]["jp"], "pending_split_step": []}
        lines = format_paper_weekly_summary({**_WEEK, "markets": {"jp": row}}).split("\n")
        self.assertTrue(lines[2].endswith("｜記録待ちの分割の銘柄 0"))

    def test_old_week_without_field_is_dash(self):
        from src.reporting.paper_weekly_summary import format_paper_weekly_summary

        null_row = {**_WEEK["markets"]["jp"], "pending_split_step": None}
        for name, row in (("missing", _WEEK["markets"]["jp"]), ("null", null_row)):
            with self.subTest(row=name):
                lines = format_paper_weekly_summary({**_WEEK, "markets": {"jp": row}}).split("\n")
                self.assertTrue(lines[2].endswith("｜記録待ちの分割の銘柄 -"))
                self.assertNotIn("記録待ちの分割の銘柄 0", lines[2])


_DRAWDOWN_KEYS = (
    "max_drawdown",
    "annualized_return",
    "calmar",
    "benchmark_max_drawdown",
    "benchmark_annualized_return",
    "benchmark_calmar",
)


class TestDrawdownLine(unittest.TestCase):
    """市場の2行の後の3行目に、落ち込み・年率・Calmar を書くこと（#3239）"""

    def test_full_fields_written(self):
        from src.reporting.paper_weekly_summary import format_paper_weekly_summary

        row = {
            **_WEEK["markets"]["jp"],
            "max_drawdown": 0.130,
            "annualized_return": 0.071,
            "calmar": 0.549,
            "benchmark_max_drawdown": 0.123,
            "benchmark_annualized_return": 0.138,
            "benchmark_calmar": 1.119,
        }
        lines = format_paper_weekly_summary({**_WEEK, "markets": {"jp": row}}).split("\n")
        self.assertEqual(len(lines), 4)
        self.assertEqual(
            lines[3],
            "　最大の落ち込み 13.00%｜年率 +7.10%｜Calmar 0.55"
            "｜ベンチマーク 最大の落ち込み 12.30%｜年率 +13.80%｜Calmar 1.12",
        )

    def test_zero_is_written_as_zero(self):
        from src.reporting.paper_weekly_summary import format_paper_weekly_summary

        row = {**_WEEK["markets"]["jp"], **{key: 0.0 for key in _DRAWDOWN_KEYS}}
        lines = format_paper_weekly_summary({**_WEEK, "markets": {"jp": row}}).split("\n")
        self.assertIn("最大の落ち込み 0.00%", lines[3])
        self.assertIn("年率 +0.00%", lines[3])
        self.assertIn("Calmar 0.00", lines[3])

    def test_null_and_missing_written_as_dash(self):
        from src.reporting.paper_weekly_summary import format_paper_weekly_summary

        null_row = {**_WEEK["markets"]["jp"], **{key: None for key in _DRAWDOWN_KEYS}}
        missing_row = dict(_WEEK["markets"]["jp"])
        expected = (
            "　最大の落ち込み -｜年率 -｜Calmar -"
            "｜ベンチマーク 最大の落ち込み -｜年率 -｜Calmar -"
        )
        for name, row in (("null", null_row), ("missing", missing_row), ("none_row", None)):
            with self.subTest(row=name):
                lines = format_paper_weekly_summary({**_WEEK, "markets": {"jp": row}}).split("\n")
                self.assertEqual(lines[3], expected)
                self.assertNotIn("0.00%", lines[3])
                self.assertNotIn("0.00", lines[3])

    def test_third_line_follows_each_market(self):
        from src.reporting.paper_weekly_summary import format_paper_weekly_summary

        lines = format_paper_weekly_summary(_WEEK).split("\n")
        self.assertEqual(len(lines), 7)
        self.assertTrue(lines[1].startswith("【jp】"))
        self.assertTrue(lines[3].startswith("　最大の落ち込み"))
        self.assertTrue(lines[4].startswith("【us】"))
        self.assertTrue(lines[6].startswith("　最大の落ち込み"))


_ALLOCATION_ROW = {
    "source": "allocation_rebalance_log",
    "initial_capital": 10000.0,
    "weekly_return": 0.0123,
    "exposure": 0.95,
    "max_exposure": 0.97,
    "fills": 1,
    "benchmark_ticker": "^GSPC",
    "max_drawdown": 0.25,
    "annualized_return": 0.18,
    "calmar": 0.72,
    "benchmark_max_drawdown": 0.12,
    "benchmark_annualized_return": 0.1,
    "benchmark_calmar": 0.8333,
}

# cores の無い _WEEK の、足す前の文（#3680。1文字も変えないことを比べる）
_WEEK_TEXT = "\n".join(
    [
        "📊 紙の売買の週の成績 2026-W49（2026-11-30〜2026-12-04）",
        "【jp】週 +0.01%｜ベンチマーク 1306.T +2.44%｜超過 -0.01%｜投資比率 0.85%｜約定 2件",
        "　部分の週 いいえ｜分割の取れない銘柄 0｜週末の終値の無い銘柄 0｜記録待ちの分割の銘柄 -",
        "　最大の落ち込み -｜年率 -｜Calmar -｜ベンチマーク 最大の落ち込み -｜年率 -｜Calmar -",
        "【us】週 +1.23%｜ベンチマーク SPY +1.00%｜超過 +0.45%｜投資比率 78.00%｜約定 5件",
        "　部分の週 はい｜分割の取れない銘柄 2｜週末の終値の無い銘柄 1｜記録待ちの分割の銘柄 -",
        "　最大の落ち込み -｜年率 -｜Calmar -｜ベンチマーク 最大の落ち込み -｜年率 -｜Calmar -",
    ]
)


class TestAllocationRows(unittest.TestCase):
    """cores.allocation があるときだけ、市場の行の後ろに allocation の行を足すこと（#3680）"""

    def test_two_rows_after_markets(self):
        from src.reporting.paper_weekly_summary import format_paper_weekly_summary

        data = {**_WEEK, "cores": {"allocation": _ALLOCATION_ROW}}
        lines = format_paper_weekly_summary(data).split("\n")
        self.assertEqual(len(lines), 9)
        self.assertEqual("\n".join(lines[:7]), _WEEK_TEXT)
        self.assertEqual(
            lines[7],
            "【allocation】週 +1.23%｜投資比率 95.00%｜最大の投資比率 97.00%｜約定 1件",
        )
        self.assertEqual(
            lines[8],
            "　最大の落ち込み 25.00%｜年率 +18.00%｜Calmar 0.72"
            "｜ベンチマーク ^GSPC 最大の落ち込み 12.00%｜年率 +10.00%｜Calmar 0.83",
        )

    def test_null_values_are_dash(self):
        from src.reporting.paper_weekly_summary import format_paper_weekly_summary

        row = {key: None for key in _ALLOCATION_ROW}
        data = {**_WEEK, "markets": {}, "cores": {"allocation": row}}
        lines = format_paper_weekly_summary(data).split("\n")
        self.assertEqual(lines[1], "市場の行なし")
        self.assertEqual(lines[2], "【allocation】週 -｜投資比率 -｜最大の投資比率 -｜約定 -")
        self.assertEqual(
            lines[3],
            "　最大の落ち込み -｜年率 -｜Calmar -"
            "｜ベンチマーク - 最大の落ち込み -｜年率 -｜Calmar -",
        )
        allocation_text = "\n".join(lines[2:])
        self.assertNotIn("0.00%", allocation_text)
        self.assertNotIn("0件", allocation_text)

    def test_null_allocation_is_one_line_before_record(self):
        from src.reporting.paper_weekly_summary import format_paper_weekly_summary

        data = {**_WEEK, "cores": {"allocation": None}}
        lines = format_paper_weekly_summary(data).split("\n")
        self.assertEqual(len(lines), 8)
        self.assertEqual("\n".join(lines[:7]), _WEEK_TEXT)
        self.assertEqual(lines[7], "【allocation】記録の前の週（行なし）")

    def test_without_cores_or_allocation_key_unchanged(self):
        from src.reporting.paper_weekly_summary import format_paper_weekly_summary

        cases = (
            ("no_cores", _WEEK),
            ("cores_null", {**_WEEK, "cores": None}),
            ("no_allocation_key", {**_WEEK, "cores": {}}),
        )
        for name, data in cases:
            with self.subTest(case=name):
                self.assertEqual(format_paper_weekly_summary(data), _WEEK_TEXT)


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
