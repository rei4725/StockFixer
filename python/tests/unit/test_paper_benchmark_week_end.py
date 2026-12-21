"""紙の週の成績のベンチマークの騰落で、取得の終わりの日が週の最後の営業日に届くかを見る（#3786）

取得の関数は偽物で差し替え、ネットワークに出ない。
"""

import unittest

import pandas as pd

from src.trading.paper_equity import _fetch_benchmark_return


def _fetcher_ending_on(last_day: str):
    """起点は求めた日のまま、終わりの日を last_day にして返す偽物の取得。"""

    def fetch(ticker, start, end):
        return {"ticker": ticker, "total_return": 0.02, "start": start, "end": last_day}

    return fetch


class TestBenchmarkEndShortOfWeekEnd(unittest.TestCase):
    """週の金曜（営業日）の終値が無く、前の営業日までで終わった結果は欠けにする"""

    # 週 2026-10-12〜16。金曜 10-16 は東証も米国も営業日
    _BASE_DAY = pd.Timestamp("2026-10-09")
    _END = "2026-10-17"

    def test_jp_end_before_friday_returns_none_with_warning(self):
        fetch = _fetcher_ending_on("2026-10-15")
        with self.assertLogs("src.trading.paper_equity", level="WARNING") as logs:
            result = _fetch_benchmark_return(fetch, "1306.T", self._BASE_DAY, self._END, "jp")
        self.assertIsNone(result)
        self.assertTrue(any("2026-10-16" in line for line in logs.output))

    def test_us_end_before_friday_returns_none_with_warning(self):
        fetch = _fetcher_ending_on("2026-10-15")
        with self.assertLogs("src.trading.paper_equity", level="WARNING") as logs:
            result = _fetch_benchmark_return(fetch, "^GSPC", self._BASE_DAY, self._END, "us")
        self.assertIsNone(result)
        self.assertTrue(any("2026-10-16" in line for line in logs.output))

    def test_end_on_friday_returns_value(self):
        fetch = _fetcher_ending_on("2026-10-16")
        result = _fetch_benchmark_return(fetch, "1306.T", self._BASE_DAY, self._END, "jp")
        self.assertAlmostEqual(result, 0.02)


class TestBenchmarkEndOnHolidayFriday(unittest.TestCase):
    """週の金曜が休場なら、前の営業日で終わった結果を今までどおり返す"""

    def test_jp_holiday_friday_returns_value(self):
        # 2026-03-20（金）は春分の日で東証は休場。週の最後の営業日は 03-19（木）
        fetch = _fetcher_ending_on("2026-03-19")
        result = _fetch_benchmark_return(
            fetch, "1306.T", pd.Timestamp("2026-03-13"), "2026-03-21", "jp"
        )
        self.assertAlmostEqual(result, 0.02)

    def test_us_holiday_friday_returns_value(self):
        # 2026-07-03（金）は独立記念日の振替で米国は休場。週の最後の営業日は 07-02（木）
        fetch = _fetcher_ending_on("2026-07-02")
        result = _fetch_benchmark_return(
            fetch, "^GSPC", pd.Timestamp("2026-06-26"), "2026-07-04", "us"
        )
        self.assertAlmostEqual(result, 0.02)

    def test_us_open_on_jp_holiday_friday_returns_none(self):
        # 2026-03-20（金）は米国では営業日なので、03-19 で終わる結果は欠け
        fetch = _fetcher_ending_on("2026-03-19")
        with self.assertLogs("src.trading.paper_equity", level="WARNING"):
            result = _fetch_benchmark_return(
                fetch, "^GSPC", pd.Timestamp("2026-03-13"), "2026-03-21", "us"
            )
        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
