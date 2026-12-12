"""レジームの判定で持った日の割合と入った・出た回の数の鍵と表のテスト（#3158）。

手で数えられる15営業日の終値の列（2024-01-01 の月曜から3週、3日線）で確かめる。
3日線を越える日の判定（up）は、添字 3・4・8・9・10・11 が True、ほかは False になる。
- 週: 金曜（添字 4・9・14）の判定は True・True・False。次の営業日から持つので、添字 5〜14 の
  10日を持つ。入るのは添字 5 の1回、出る回は無い（添字 14 の False は並びの外で効く）
- 日: 前の日の判定で持つので、添字 4・5・9・10・11・12 の6日を持つ。入るのは添字 4 と 9 の
  2回、出るのは添字 6 と 13 の2回。1回あたり 6÷2=3日
"""

import pandas as pd
import pytest

from src.backtest.index_strategies_report import regime_exposure_stats
from src.reporting.index_strategies_summary import (
    EXPOSURE_COLUMNS,
    TABLE_BUILDERS,
    build_exposure_table,
    build_index_strategies_table,
)

_CLOSES = [10, 10, 10, 11, 12, 9, 8, 7, 12, 13, 14, 15, 8, 7, 6]


def _close() -> pd.Series:
    index = pd.bdate_range("2024-01-01", periods=len(_CLOSES))
    return pd.Series(_CLOSES, index=index, dtype=float)


def _by_speed(rows: list) -> dict:
    return {row["speed"]: row for row in rows}


def test_weekly_stats_hand_counted():
    row = _by_speed(regime_exposure_stats(_close(), ma_window=3))["weekly"]

    assert row["exposure"] == pytest.approx(10 / 15)
    assert row["entries"] == 1
    assert row["exits"] == 0
    assert row["avg_holding_days"] == pytest.approx(10.0)


def test_daily_stats_hand_counted():
    row = _by_speed(regime_exposure_stats(_close(), ma_window=3))["daily"]

    assert row["exposure"] == pytest.approx(6 / 15)
    assert row["entries"] == 2
    assert row["exits"] == 2
    assert row["avg_holding_days"] == pytest.approx(3.0)


def test_rows_in_speed_order_with_json_types():
    rows = regime_exposure_stats(_close(), ma_window=3)

    assert [row["speed"] for row in rows] == ["weekly", "daily"]
    assert list(rows[0]) == ["speed", "exposure", "entries", "exits", "avg_holding_days"]
    for row in rows:
        assert type(row["exposure"]) is float
        assert type(row["entries"]) is int
        assert type(row["exits"]) is int


def test_never_held_gives_zero_and_none():
    falling = pd.Series(
        [10.0 - i for i in range(10)], index=pd.bdate_range("2024-01-01", periods=10)
    )

    for row in regime_exposure_stats(falling, ma_window=3):
        assert row["exposure"] == 0.0
        assert row["entries"] == 0
        assert row["exits"] == 0
        assert row["avg_holding_days"] is None


def test_exposure_table_columns_and_rows():
    report = {"regime_exposure_stats": regime_exposure_stats(_close(), ma_window=3)}

    table = build_exposure_table(report)

    assert list(table.columns) == list(EXPOSURE_COLUMNS)
    assert list(EXPOSURE_COLUMNS) == [
        "speed",
        "exposure",
        "entries",
        "exits",
        "avg_holding_days",
    ]
    assert list(table["speed"]) == ["weekly", "daily"]
    assert list(table["entries"]) == [1, 2]
    assert list(table["exits"]) == [0, 2]


def test_exposure_table_empty_for_old_report():
    table = build_exposure_table({"as_of": "2026-12-05", "strategies": {}})

    assert table.empty
    assert list(table.columns) == list(EXPOSURE_COLUMNS)


def test_exposure_table_registered():
    assert "exposure" in TABLE_BUILDERS
    assert list(TABLE_BUILDERS)[:4] == ["strategies", "leverage", "variants", "yearly"]
    table = build_index_strategies_table({}, "exposure")
    assert list(table.columns) == list(EXPOSURE_COLUMNS)
