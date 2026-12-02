"""週報の全体平均正解率と多数派の基準の下に、市場ごとの行を足すテスト（#2436）。"""

import unittest
from unittest.mock import patch

import pandas as pd


def _accuracy_df(markets=("jp", "jp", "us")) -> pd.DataFrame:
    symbols = ["7203", "6758", "AAPL"][: len(markets)]
    return pd.DataFrame(
        {
            "market": list(markets),
            "symbol": symbols,
            "direction_accuracy": [0.70, 0.60, 0.50][: len(markets)],
            "mean_abs_error": [0.012, 0.013, 0.015][: len(markets)],
            "n_samples": [30, 30, 30][: len(markets)],
        }
    )


_FOUR_WEEK = {
    "direction_accuracy": 0.638,
    "majority_baseline_accuracy": 0.638,
    "predicted_up_rate": 1.0,
    "hit_rate_minus_majority": 0.0,
    "n_scored": 1200,
}

_BY_MARKET = {
    "jp": {
        "direction_accuracy": 0.663,
        "majority_baseline_accuracy": 0.663,
        "predicted_up_rate": 1.0,
        "hit_rate_minus_majority": 0.0,
    },
    "us": {
        "direction_accuracy": 0.624,
        "majority_baseline_accuracy": 0.600,
        "predicted_up_rate": 0.9,
        "hit_rate_minus_majority": 0.024,
    },
}


def _report(by_market) -> list[dict]:
    window = dict(_FOUR_WEEK)
    if by_market is not None:
        window["by_market"] = by_market
    return [{"date": "2026-12-02", "models": {"production": {"1": {"four_week": window}}}}]


def _send(accuracy_df, accuracy_reports) -> list[str]:
    from src.reporting.discord.discord_utils import send_weekly_report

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


def _prefix(lines: list[str]) -> list[str]:
    """全体平均正解率と全体の基準の行まで（足した行より前）を返す。"""
    idx = next(i for i, line in enumerate(lines) if "全体平均正解率" in line)
    end = idx + 1
    if end < len(lines) and lines[end].startswith("多数派の基準="):
        end += 1
    return lines[:end]


class TestWeeklyReportMarketLines(unittest.TestCase):
    def test_market_lines_for_two_markets(self):
        """2市場の accuracy_df と by_market から市場ごとの行を出す"""
        lines = _send(_accuracy_df(), _report(_BY_MARKET))
        text = "\n".join(lines)
        self.assertIn("**全体平均正解率**: 60.0% (3銘柄)", text)
        self.assertIn("• jp: 平均正解率 65.0%（2 銘柄）", lines)
        self.assertIn("• us: 平均正解率 50.0%（1 銘柄）", lines)
        self.assertIn("• jp: 多数派の基準=66.3%, 予想の上げ率=100.0%, 基準差=+0.0%", lines)
        self.assertIn("• us: 多数派の基準=60.0%, 予想の上げ率=90.0%, 基準差=+2.4%", lines)
        idx = next(i for i, line in enumerate(lines) if "全体平均正解率" in line)
        self.assertTrue(lines[idx + 1].startswith("多数派の基準=63.8%"))
        self.assertEqual(lines[idx + 2], "• jp: 平均正解率 65.0%（2 銘柄）")

    def test_prefix_unchanged_for_single_market_and_no_by_market(self):
        """1市場だけ・by_market が無いとき、足した行より前の文と全体の値は変わらない"""
        single = _send(_accuracy_df(("jp",)), _report(None))
        self.assertEqual(
            _prefix(single)[-2:],
            [
                "**全体平均正解率**: 70.0% (1銘柄)",
                "多数派の基準=63.8%, 予想の上げ率=100.0%, 基準差=+0.0%"
                " (results/accuracy/2026-12-02.json の production・1日先・four_week)",
            ],
        )
        self.assertFalse(any("多数派の基準" in line and "•" in line for line in single))
        with_markets = _send(_accuracy_df(("jp",)), _report(_BY_MARKET))
        self.assertEqual(_prefix(with_markets), _prefix(single))

    def test_no_market_baseline_for_missing_or_invalid_values(self):
        """鍵が無い・null・数でない市場は基準の行を出さない（0 にしない）"""
        by_market = {
            "jp": {**_BY_MARKET["jp"], "majority_baseline_accuracy": None},
            "us": {k: v for k, v in _BY_MARKET["us"].items() if k != "predicted_up_rate"},
            "xx": {**_BY_MARKET["us"], "hit_rate_minus_majority": "n/a"},
            "zz": None,
        }
        lines = _send(_accuracy_df(), _report(by_market))
        self.assertFalse(any(line.startswith("• ") and "多数派の基準" in line for line in lines))
        self.assertIn("• jp: 平均正解率 65.0%（2 銘柄）", lines)


if __name__ == "__main__":
    unittest.main()
