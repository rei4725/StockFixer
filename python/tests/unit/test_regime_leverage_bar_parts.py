"""レジームレバレッジ戦略の部品 partial_bar_volume_ratio と usdjpy_at_bar の境目を直に確かめる(#3090)。

DB と FileLock は使わない、純な関数のテストである。
"""

from __future__ import annotations

from datetime import date
from typing import List, Optional
from unittest.mock import patch

import pandas as pd
import pytest

from src.trading.regime_leverage_strategy import bar_fx
from src.trading.regime_leverage_strategy.bar_fx import usdjpy_at_bar
from src.trading.regime_leverage_strategy.partial_bar import partial_bar_volume_ratio


def _bars(previous: List[float], last: Optional[float]) -> "tuple[pd.DataFrame, pd.Timestamp]":
    """直前の足の出来高 previous と、判定する足の出来高 last の日足を作る。"""
    volumes = list(previous) + [last]
    index = pd.bdate_range("2026-01-05", periods=len(volumes))
    df = pd.DataFrame({"Close": [100.0] * len(volumes), "Volume": volumes}, index=index)
    return df, index[-1]


# --- partial_bar_volume_ratio ---


def test_ratio_exactly_point_three_is_not_partial() -> None:
    df, bar_at = _bars([1000.0] * 20, 300.0)
    assert partial_bar_volume_ratio(df, bar_at) is None


def test_ratio_just_below_point_three_is_returned() -> None:
    df, bar_at = _bars([1000.0] * 20, 299.0)
    assert partial_bar_volume_ratio(df, bar_at) == pytest.approx(0.299)


def test_exactly_ten_baseline_bars_is_judged() -> None:
    df, bar_at = _bars([1000.0] * 10, 150.0)
    assert partial_bar_volume_ratio(df, bar_at) == pytest.approx(0.15)


def test_nine_baseline_bars_is_not_judged() -> None:
    df, bar_at = _bars([1000.0] * 9, 150.0)
    assert partial_bar_volume_ratio(df, bar_at) is None


def test_only_last_twenty_baseline_bars_are_used() -> None:
    # 古い20本が100、新しい20本が1000。全40本なら中央値は550で比は0.45になり None のはず
    df, bar_at = _bars([100.0] * 20 + [1000.0] * 20, 250.0)
    assert partial_bar_volume_ratio(df, bar_at) == pytest.approx(0.25)


def test_bars_older_than_twenty_do_not_change_result() -> None:
    df_a, bar_at_a = _bars([1.0] * 5 + [1000.0] * 20, 250.0)
    df_b, bar_at_b = _bars([1e9] * 5 + [1000.0] * 20, 250.0)
    result_a = partial_bar_volume_ratio(df_a, bar_at_a)
    result_b = partial_bar_volume_ratio(df_b, bar_at_b)
    assert result_a == pytest.approx(0.25)
    assert result_b == result_a


def test_zero_volume_in_baseline_is_not_counted_for_median() -> None:
    # 0を数えれば20本の中央値は500で比は0.4になり None のはず
    df, bar_at = _bars([0.0] * 10 + [1000.0] * 10, 200.0)
    assert partial_bar_volume_ratio(df, bar_at) == pytest.approx(0.2)


def test_zero_volume_in_baseline_is_not_counted_for_bar_count() -> None:
    # 0を数えれば14本で判定するが、0より大きいのは9本なので見分けない
    df, bar_at = _bars([1000.0] * 4 + [0.0] * 5 + [1000.0] * 5, 150.0)
    assert partial_bar_volume_ratio(df, bar_at) is None


# --- usdjpy_at_bar ---


def _fx(closes: List[float], start: str = "2026-11-16", tz: Optional[str] = None) -> pd.DataFrame:
    index = pd.date_range(start, periods=len(closes), freq="D", tz=tz)
    return pd.DataFrame({"Close": closes}, index=index)


@pytest.mark.parametrize("bad_close", [float("nan"), 0.0])
def test_last_close_invalid_returns_latest_rate_with_one_warning(bad_close: float) -> None:
    fx_df = _fx([150.0, bad_close, 160.0])
    with patch.object(bar_fx, "logger") as logger:
        rate = usdjpy_at_bar(fx_df, "2026-11-17", latest_rate=155.0)
    assert rate == 155.0
    assert logger.warning.call_count == 1


def test_valid_close_does_not_warn() -> None:
    fx_df = _fx([150.0, 151.0, 160.0])
    with patch.object(bar_fx, "logger") as logger:
        rate = usdjpy_at_bar(fx_df, "2026-11-17", latest_rate=155.0)
    assert rate == 151.0
    logger.warning.assert_not_called()


def test_tz_aware_fx_index_selects_last_row_on_or_before_bar_date() -> None:
    fx_df = _fx([150.0, 151.0, 152.0], tz="Asia/Tokyo")
    with patch.object(bar_fx, "logger") as logger:
        rate = usdjpy_at_bar(fx_df, "2026-11-17", latest_rate=155.0)
    assert rate == 151.0
    logger.warning.assert_not_called()


@pytest.mark.parametrize(
    "bar_date",
    ["2026-11-17", pd.Timestamp("2026-11-17"), date(2026, 11, 17)],
    ids=["str", "timestamp", "date"],
)
def test_bar_date_types_return_same_rate(bar_date: object) -> None:
    fx_df = _fx([150.0, 151.0, 152.0])
    assert usdjpy_at_bar(fx_df, bar_date, latest_rate=155.0) == 151.0
