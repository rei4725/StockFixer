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
