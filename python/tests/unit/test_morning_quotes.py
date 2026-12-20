"""朝の目線の終値の部品 market_data.morning_quotes._to_quote を直に呼ぶテスト（#3707）。

yfinance には出ない。表は手で作り、期待値は手で数えた値で書く。
"""

from datetime import date

import pandas as pd

from src.market_data.morning_quotes import CloseQuote, _to_quote


def _frame(closes: list[object], end: str, column: str = "Close") -> pd.DataFrame:
    index = pd.date_range(end=end, periods=len(closes), freq="D")
    return pd.DataFrame({column: closes}, index=index)


def test_frame_without_close_column_is_none():
    df = _frame([100.0, 101.0, 103.0], "2026-11-17", column="Open")
    assert _to_quote("^GSPC", df) is None


def test_last_bar_nan_uses_two_bars_before_it():
    # 11-15: 100, 11-16: 101, 11-17: NaN → 最後の数のある足は 11-16
    df = _frame([100.0, 101.0, float("nan")], "2026-11-17")
    assert _to_quote("^N225", df) == CloseQuote("^N225", 101.0, 100.0, date(2026, 11, 16))


def test_middle_bar_nan_is_skipped_for_prev_close():
    # 11-14: 99, 11-15: 100, 11-16: NaN, 11-17: 103 → prev_close は 11-15 の 100
    df = _frame([99.0, 100.0, float("nan"), 103.0], "2026-11-17")
    assert _to_quote("^SOX", df) == CloseQuote("^SOX", 103.0, 100.0, date(2026, 11, 17))


def test_only_one_numeric_close_is_none():
    df = _frame([float("nan"), 101.0, float("nan")], "2026-11-17")
    assert _to_quote("^TNX", df) is None


def test_non_numeric_string_close_is_dropped_as_missing():
    # 11-15: 100, 11-16: "n/a", 11-17: 102 → 文字の足を落とし prev_close は 11-15 の 100
    df = _frame([100.0, "n/a", 102.0], "2026-11-17")
    assert _to_quote("NIY=F", df) == CloseQuote("NIY=F", 102.0, 100.0, date(2026, 11, 17))
