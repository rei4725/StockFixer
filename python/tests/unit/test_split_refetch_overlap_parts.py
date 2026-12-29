"""
split_refetch の重ねて取る足の部品6つの直のテスト（#3923）

overlap_fetch_start・bars_after・bars_from・stock_split_ratios・
overlap_close_mismatch・replace_bars を、DB もネットも使わず小さな DataFrame で確かめる。
yfinance の形の時差つきの足（Asia/Tokyo・America/New_York）を取引所の日付でそろえることを含む。
"""

import numpy as np
import pandas as pd
import pytest

from src.market_data.split_refetch import (
    OVERLAP_BARS,
    OVERLAP_CLOSE_TOLERANCE,
    bars_after,
    bars_from,
    overlap_close_mismatch,
    overlap_fetch_start,
    replace_bars,
    stock_split_ratios,
)


def _bars(days, closes, tz=None, name="Date"):
    index = pd.DatetimeIndex(pd.to_datetime(days), name=name)
    if tz is not None:
        index = index.tz_localize(tz)
    return pd.DataFrame({"Close": [float(c) for c in closes]}, index=index)


DAYS7 = [
    "2026-12-01",
    "2026-12-02",
    "2026-12-03",
    "2026-12-04",
    "2026-12-07",
    "2026-12-08",
    "2026-12-09",
]


# --- 定数 ---


def test_constants():
    assert OVERLAP_BARS == 5
    assert OVERLAP_CLOSE_TOLERANCE == 0.03


# --- overlap_fetch_start ---


def test_overlap_fetch_start_more_than_five_bars():
    db = _bars(DAYS7, range(7))
    # 7本のうち直近5本の最初は 3本目
    assert overlap_fetch_start(db) == "2026-12-03"


def test_overlap_fetch_start_fewer_than_five_bars():
    db = _bars(DAYS7[:3], range(3))
    assert overlap_fetch_start(db) == "2026-12-01"


def test_overlap_fetch_start_unsorted_bars():
    shuffled = [DAYS7[i] for i in (6, 0, 4, 2, 5, 1, 3)]
    db = _bars(shuffled, range(7))
    assert overlap_fetch_start(db) == "2026-12-03"


@pytest.mark.parametrize("tz", ["Asia/Tokyo", "America/New_York", "UTC"])
def test_overlap_fetch_start_tz_aware(tz):
    db = _bars(DAYS7, range(7), tz=tz)
    assert overlap_fetch_start(db) == "2026-12-03"


def test_overlap_fetch_start_custom_n_bars():
    db = _bars(DAYS7, range(7))
    assert overlap_fetch_start(db, n_bars=2) == "2026-12-08"


# --- bars_after ---


def test_bars_after_none_and_empty_pass_through():
    latest = pd.Timestamp("2026-12-03")
    assert bars_after(None, latest) is None
    empty = _bars([], [])
    assert bars_after(empty, latest) is empty


def test_bars_after_tokyo_bars_cut_by_exchange_day():
    # 東京の 0 時は UTC では前日の 15 時。UTC に直すと1日ずれる
    fresh = _bars(DAYS7[:5], range(5), tz="Asia/Tokyo")
    out = bars_after(fresh, pd.Timestamp("2026-12-03"))
    assert list(out.index.strftime("%Y-%m-%d")) == ["2026-12-04", "2026-12-07"]
    assert str(out.index.tz) == "Asia/Tokyo"


def test_bars_after_tz_aware_latest():
    fresh = _bars(DAYS7[:5], range(5), tz="America/New_York")
    latest = pd.Timestamp("2026-12-03", tz="Asia/Tokyo")
    out = bars_after(fresh, latest)
    assert list(out.index.strftime("%Y-%m-%d")) == ["2026-12-04", "2026-12-07"]


# --- bars_from ---


def test_bars_from_empty_returns_empty():
    empty = _bars([], [])
    out = bars_from(empty, "2026-12-03")
    assert out.empty
    assert list(out.columns) == ["Close"]


@pytest.mark.parametrize("tz", [None, "Asia/Tokyo", "America/New_York"])
def test_bars_from_cuts_by_exchange_day(tz):
    df = _bars(DAYS7[:5], range(5), tz=tz)
    out = bars_from(df, "2026-12-03")
    assert list(out.index.strftime("%Y-%m-%d")) == ["2026-12-03", "2026-12-04", "2026-12-07"]


# --- stock_split_ratios ---


def test_stock_split_ratios_none_and_missing_column():
    assert stock_split_ratios(None) == []
    assert stock_split_ratios(_bars(DAYS7[:2], [1, 2])) == []


def test_stock_split_ratios_drops_zero_and_unreadable():
    df = _bars(DAYS7[:5], range(5))
    df["Stock Splits"] = [0.0, 2.0, "x", None, 0.5]
    assert stock_split_ratios(df) == [2.0, 0.5]


# --- overlap_close_mismatch ---


@pytest.mark.parametrize("ratio", [1.029, 0.971, 1.0])
def test_overlap_close_mismatch_within_tolerance(ratio):
    db = _bars(DAYS7[:3], [100, 100, 100])
    fresh = _bars(DAYS7[:3], [100, 100, 100 * ratio])
    assert overlap_close_mismatch(db, fresh) is None


@pytest.mark.parametrize("ratio", [1.031, 0.969])
def test_overlap_close_mismatch_beyond_tolerance(ratio):
    db = _bars(DAYS7[:3], [100, 100, 100])
    fresh = _bars(DAYS7[:3], [100, 100, 100 * ratio])
    assert overlap_close_mismatch(db, fresh) == pytest.approx(ratio)


def test_overlap_close_mismatch_mixed_returns_worst():
    db = _bars(DAYS7[:3], [100, 100, 100])
    fresh = _bars(DAYS7[:3], [104, 95, 100])
    assert overlap_close_mismatch(db, fresh) == pytest.approx(0.95)
    fresh = _bars(DAYS7[:3], [106, 95, 100])
    assert overlap_close_mismatch(db, fresh) == pytest.approx(1.06)


def test_overlap_close_mismatch_ignores_zero_and_nan_db_close():
    db = _bars(DAYS7[:3], [0, np.nan, 100])
    fresh = _bars(DAYS7[:3], [100, 100, 101])
    assert overlap_close_mismatch(db, fresh) is None
    fresh = _bars(DAYS7[:3], [100, 100, 110])
    assert overlap_close_mismatch(db, fresh) == pytest.approx(1.1)


def test_overlap_close_mismatch_no_overlap_or_no_close_or_empty():
    db = _bars(DAYS7[:3], [100, 100, 100])
    assert overlap_close_mismatch(db, _bars(DAYS7[4:], [50, 50, 50])) is None
    no_close = pd.DataFrame({"Open": [50.0]}, index=pd.DatetimeIndex([DAYS7[0]]))
    assert overlap_close_mismatch(db, no_close) is None
    assert overlap_close_mismatch(no_close, _bars(DAYS7[:1], [50])) is None
    assert overlap_close_mismatch(db, _bars([], [])) is None
    assert overlap_close_mismatch(db, None) is None


def test_overlap_close_mismatch_duplicate_day_uses_last_row():
    db = _bars([DAYS7[0], DAYS7[0]], [50, 100])
    fresh = _bars([DAYS7[0]], [100])
    assert overlap_close_mismatch(db, fresh) is None
    db = _bars([DAYS7[0]], [100])
    fresh = _bars([DAYS7[0], DAYS7[0]], [100, 50])
    assert overlap_close_mismatch(db, fresh) == pytest.approx(0.5)


@pytest.mark.parametrize("tz", ["Asia/Tokyo", "America/New_York"])
def test_overlap_close_mismatch_tz_aware_fresh_against_naive_db(tz):
    db = _bars(DAYS7[:3], [100, 100, 100])
    fresh = _bars(DAYS7[:3], [100, 100, 50], tz=tz)
    assert overlap_close_mismatch(db, fresh) == pytest.approx(0.5)


# --- replace_bars ---


def _db_two_cols(days, tz=None):
    index = pd.DatetimeIndex(pd.to_datetime(days), name="Date")
    if tz is not None:
        index = index.tz_localize(tz)
    n = len(days)
    return pd.DataFrame(
        {"Close": [100.0 + i for i in range(n)], "Volume": [1000.0 + i for i in range(n)]},
        index=index,
    )


def _repairs(days, tz):
    index = pd.DatetimeIndex(pd.to_datetime(days))
    if tz is not None:
        index = index.tz_localize(tz)
    n = len(days)
    # 列の並びを DB と逆にし、DB に無い列を足す
    return pd.DataFrame(
        {
            "Volume": [9000.0 + i for i in range(n)],
            "Extra": [1.0] * n,
            "Close": [900.0 + i for i in range(n)],
        },
        index=index,
    )[::-1]


@pytest.mark.parametrize(
    "db_tz,repair_tz",
    [
        (None, None),
        (None, "Asia/Tokyo"),
        ("Asia/Tokyo", "Asia/Tokyo"),
        ("Asia/Tokyo", "America/New_York"),
        ("America/New_York", None),
    ],
)
def test_replace_bars_keeps_tz_name_columns_and_other_rows(db_tz, repair_tz):
    db = _db_two_cols(DAYS7[:5], tz=db_tz)
    repairs = _repairs([DAYS7[3], DAYS7[1]], tz=repair_tz)
    out = replace_bars(db, repairs)

    assert list(out.columns) == ["Close", "Volume"]
    assert out.index.name == "Date"
    assert str(out.index.tz) == str(db_tz) if db_tz else out.index.tz is None
    assert out.index.is_monotonic_increasing
    assert list(out.index.strftime("%Y-%m-%d")) == DAYS7[:5]
    # repairs は 12-04 に 900、12-02 に 901 を持つ
    assert list(out["Close"]) == [100.0, 901.0, 102.0, 900.0, 104.0]
    assert list(out["Volume"]) == [1000.0, 9001.0, 1002.0, 9000.0, 1004.0]


@pytest.mark.parametrize(
    "db_tz,repair_tz", [(None, None), ("Asia/Tokyo", "America/New_York"), (None, "Asia/Tokyo")]
)
def test_replace_bars_all_days_replaced(db_tz, repair_tz):
    db = _db_two_cols(DAYS7[:2], tz=db_tz)
    repairs = _repairs(DAYS7[:2], tz=repair_tz)
    out = replace_bars(db, repairs)

    assert list(out.columns) == ["Close", "Volume"]
    assert out.index.name == "Date"
    assert str(out.index.tz) == str(db_tz) if db_tz else out.index.tz is None
    assert list(out.index.strftime("%Y-%m-%d")) == DAYS7[:2]
    assert list(out["Close"]) == [900.0, 901.0]
