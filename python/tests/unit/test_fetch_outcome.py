"""market_data/fetch_outcome.py の結果の形を作る関数のテスト（#3244）"""

import pandas as pd

from src.market_data.fetch_outcome import (
    _count_weekdays_behind,
    _price_step_result,
    _raw_only_result,
)
from src.market_data.quality_check import QualityCheckResult


def test_raw_only_result_returns_none_for_none():
    assert _raw_only_result("us", "AAPL", None) is None


def test_raw_only_result_returns_none_for_empty_frame():
    assert _raw_only_result("us", "AAPL", pd.DataFrame()) is None


def test_raw_only_result_keeps_bars_without_features():
    bars = pd.DataFrame({"Close": [1.0]}, index=pd.to_datetime(["2026-12-01"]))
    market, symbol, data, raw, quality = _raw_only_result("us", "AAPL", bars)
    assert (market, symbol, data, quality) == ("us", "AAPL", None, None)
    assert raw is bars


def test_price_step_result_has_warning_quality_and_no_features():
    bars = pd.DataFrame({"Close": [1.0]}, index=pd.to_datetime(["2026-12-01"]))
    steps = [("2026-12-01", 2.0)]
    market, symbol, data, raw, quality = _price_step_result("jp", "7203", steps, bars)
    assert (market, symbol, data) == ("jp", "7203", None)
    assert raw is bars
    assert isinstance(quality, QualityCheckResult)
    assert quality.passed is True
    assert len(quality.issues) == 1


def test_count_weekdays_behind_counts_weekdays_after_latest():
    # 2026-12-04（金）の次から 2026-12-09（水）まで: 月・火・水 の3日
    assert _count_weekdays_behind(pd.Timestamp("2026-12-04"), "2026-12-09", "us") == 3
