"""紙の週の成績のベンチマークの騰落 _fetch_benchmark_return の枝のユニットテスト（#3213）

取得の関数は偽物で差し替え、ネットワークに出ない。
"""

import unittest

import pandas as pd

from src.trading.paper_equity import _BENCHMARK_LOOKBACK_BDAYS, _fetch_benchmark_return

_TICKER = "1306.T"
_END = "2026-10-17"
# 金曜。1営業日前は 2026-10-08（木）
_BASE_DAY = pd.Timestamp("2026-10-09")


class TestFetchBenchmarkReturnBranches(unittest.TestCase):
    """さかのぼりの上限・start の無い結果・2回目で起点が合う枝"""

    def test_gives_up_after_lookback_and_returns_none_with_warning(self):
        calls = []

        def always_later(ticker, start, end):
            calls.append(start)
            # 起点が毎回求めた日より後ろにずれる
            later = (pd.Timestamp(start) + pd.offsets.BDay(1)).date().isoformat()
            return {"ticker": ticker, "total_return": 0.05, "start": later, "end": end}

        with self.assertLogs("src.trading.paper_equity", level="WARNING") as logs:
            result = _fetch_benchmark_return(always_later, _TICKER, _BASE_DAY, _END)

        self.assertIsNone(result)
        self.assertEqual(len(calls), _BENCHMARK_LOOKBACK_BDAYS + 1)
        self.assertEqual(calls[0], "2026-10-09")
        self.assertEqual(
            calls[-1], (_BASE_DAY - pd.offsets.BDay(_BENCHMARK_LOOKBACK_BDAYS)).date().isoformat()
        )
        self.assertTrue(any("見つからない" in line for line in logs.output))

    def test_result_without_start_returns_first_value(self):
        calls = []

        def no_start(ticker, start, end):
            calls.append(start)
            return {"ticker": ticker, "total_return": 0.03, "end": end}

        result = _fetch_benchmark_return(no_start, _TICKER, _BASE_DAY, _END)

        self.assertAlmostEqual(result, 0.03)
        self.assertEqual(calls, ["2026-10-09"])

    def test_second_attempt_matches_and_returns_second_value(self):
        calls = []

        def later_then_match(ticker, start, end):
            calls.append(start)
            if len(calls) == 1:
                return {"ticker": ticker, "total_return": 0.01, "start": "2026-10-12", "end": end}
            return {"ticker": ticker, "total_return": 0.04, "start": start, "end": end}

        result = _fetch_benchmark_return(later_then_match, _TICKER, _BASE_DAY, _END)

        self.assertAlmostEqual(result, 0.04)
        self.assertEqual(calls, ["2026-10-09", "2026-10-08"])


if __name__ == "__main__":
    unittest.main()
