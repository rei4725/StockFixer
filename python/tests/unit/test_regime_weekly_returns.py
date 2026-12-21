"""build_regime_weekly_returns（紙のレジームレバレッジの週の騰落）のテスト（#3177）。"""

import pandas as pd
import pytest

from src.reporting.regime_leverage_trend import build_regime_weekly_returns


def _equity(values: dict[str, float]) -> pd.Series:
    return pd.Series(
        list(values.values()), index=pd.DatetimeIndex(pd.to_datetime(list(values.keys())))
    )


def test_weekly_return_uses_last_value_up_to_prev_and_next_sunday():
    # 米国の 2026-11-09（月）〜 11-13（金）の週。前の日曜は 11-08、次の日曜は 11-15
    equity = _equity(
        {
            "2026-11-06": 900.0,
            "2026-11-08": 1000.0,  # 前の日曜以前の最後
            "2026-11-10": 1020.0,
            "2026-11-14": 1080.0,
            "2026-11-15": 1100.0,  # 次の日曜以前の最後
            "2026-11-16": 5000.0,  # 次の週の行は使わない
        }
    )
    df = build_regime_weekly_returns(equity, [("2026-W46", "2026-11-09", "2026-11-13")])

    assert list(df.columns) == ["week", "regime_weekly_return"]
    assert list(df["week"]) == ["2026-W46"]
    assert df["regime_weekly_return"].iloc[0] == pytest.approx(1100.0 / 1000.0 - 1.0)


def test_week_without_row_before_prev_sunday_is_empty():
    equity = _equity({"2026-11-10": 1000.0, "2026-11-15": 1100.0, "2026-11-22": 1210.0})
    df = build_regime_weekly_returns(
        equity,
        [("2026-W46", "2026-11-09", "2026-11-13"), ("2026-W47", "2026-11-16", "2026-11-20")],
    )

    assert list(df["week"]) == ["2026-W46", "2026-W47"]
    assert pd.isna(df["regime_weekly_return"].iloc[0])
    assert df["regime_weekly_return"].iloc[1] == pytest.approx(1210.0 / 1100.0 - 1.0)


def test_non_positive_denominator_and_bad_dates_are_empty():
    equity = _equity({"2026-11-08": 0.0, "2026-11-15": 1100.0})
    df = build_regime_weekly_returns(
        equity,
        [("2026-W46", "2026-11-09", "2026-11-13"), ("2026-W47", "", None)],
    )

    assert df["regime_weekly_return"].isna().all()


def test_empty_equity_gives_empty_values():
    df = build_regime_weekly_returns(
        pd.Series(dtype=float), [("2026-W46", "2026-11-09", "2026-11-13")]
    )

    assert list(df["week"]) == ["2026-W46"]
    assert df["regime_weekly_return"].isna().all()


# --- 週の境の土日に週次の回の行が無い週（#3797） ---
# 米国の 2026-11-16（月）〜 11-20（金）の週。前の土日は 11-14・11-15、次の土日は 11-21・11-22
_W47 = [("2026-W47", "2026-11-16", "2026-11-20")]
_LOGGER = "src.reporting.regime_leverage_trend"


def test_missing_week_end_weekend_row_with_position_is_empty_and_warns(caplog):
    # 次の土日の行が無く、金曜の日次の回の行（持ち高あり）だけがある
    equity = _equity({"2026-11-15": 1000.0, "2026-11-20": 1080.0})
    shares = _equity({"2026-11-15": 10.0, "2026-11-20": 10.0})

    with caplog.at_level("WARNING", logger=_LOGGER):
        df = build_regime_weekly_returns(equity, _W47, shares=shares)

    assert pd.isna(df["regime_weekly_return"].iloc[0])
    assert "2026-W47" in caplog.text
    assert "2026-11-22" in caplog.text


def test_missing_week_start_weekend_row_with_position_is_empty_and_warns(caplog):
    # 前の土日の行が無く、前の金曜の日次の回の行（持ち高あり）だけがある
    equity = _equity({"2026-11-13": 1000.0, "2026-11-22": 1080.0})
    shares = _equity({"2026-11-13": 10.0, "2026-11-22": 10.0})

    with caplog.at_level("WARNING", logger=_LOGGER):
        df = build_regime_weekly_returns(equity, _W47, shares=shares)

    assert pd.isna(df["regime_weekly_return"].iloc[0])
    assert "2026-W47" in caplog.text
    assert "2026-11-15" in caplog.text


def test_saturday_row_counts_as_weekend_row():
    equity = _equity({"2026-11-14": 1000.0, "2026-11-21": 1100.0})
    shares = _equity({"2026-11-14": 10.0, "2026-11-21": 10.0})

    df = build_regime_weekly_returns(equity, _W47, shares=shares)

    assert df["regime_weekly_return"].iloc[0] == pytest.approx(1100.0 / 1000.0 - 1.0)


def test_missing_weekend_rows_without_position_use_previous_value(caplog):
    # 持ち高の無い週は、土日の行が無くても今どおり前の値で測る
    equity = _equity({"2026-11-13": 1000.0, "2026-11-20": 1000.0, "2026-11-25": 1200.0})
    shares = _equity({"2026-11-13": 0.0, "2026-11-20": 0.0, "2026-11-25": 5.0})

    with caplog.at_level("WARNING", logger=_LOGGER):
        df = build_regime_weekly_returns(equity, _W47, shares=shares)

    assert df["regime_weekly_return"].iloc[0] == pytest.approx(0.0)
    assert "2026-W47" not in caplog.text


def test_without_shares_missing_weekend_rows_are_not_checked():
    equity = _equity({"2026-11-15": 1000.0, "2026-11-20": 1080.0})

    df = build_regime_weekly_returns(equity, _W47)

    assert df["regime_weekly_return"].iloc[0] == pytest.approx(1080.0 / 1000.0 - 1.0)
