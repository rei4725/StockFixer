"""SPY の週の最後の足ごとの終値・200日線・離れ・ATR14・regime_up の表（#3159）のテスト。

DB にも実の yfinance にも行かない。
"""

import sys
from io import StringIO

import numpy as np
import pandas as pd
import pytest
import run_regime_leverage_trend

from src.reporting.regime_leverage_trend import build_regime_weeks_table

_WEEK_COLUMNS = [
    "week_end",
    "close_usd",
    "ma200_usd",
    "distance_from_ma200",
    "atr14_usd",
    "regime_up",
]


def _daily() -> pd.DataFrame:
    """3週の日足。週の最後の足だけが意味のある値で、ほかの足は 1.0 にしてある。

    - 1週目（2026-11-02〜06）: 最後の足 11-06 は MA200 が NaN
    - 2週目（11-09〜13）: 最後の足 11-13 は 終値 110・MA200 100 で線を越える
    - 3週目（11-16〜19、金曜の足が無い）: 最後の足 11-19 は 終値 95・MA200 100 で線を割る
    """
    days = list(pd.bdate_range("2026-11-02", "2026-11-19"))
    df = pd.DataFrame(
        {"Close": 1.0, "MA200": 1.0, "ATR14": 1.0},
        index=pd.DatetimeIndex(days),
    )
    df.loc[pd.Timestamp("2026-11-06"), ["Close", "MA200", "ATR14"]] = [100.0, np.nan, 2.0]
    df.loc[pd.Timestamp("2026-11-13"), ["Close", "MA200", "ATR14"]] = [110.0, 100.0, 3.0]
    df.loc[pd.Timestamp("2026-11-19"), ["Close", "MA200", "ATR14"]] = [95.0, 100.0, 4.0]
    return df


def test_build_regime_weeks_table_takes_last_bar_of_each_w_fri_week():
    df = build_regime_weeks_table(_daily(), weeks=10)

    assert list(df.columns) == _WEEK_COLUMNS
    assert list(df["week_end"]) == ["2026-11-06", "2026-11-13", "2026-11-19"]
    assert list(df["close_usd"]) == [100.0, 110.0, 95.0]
    assert list(df["atr14_usd"]) == [2.0, 3.0, 4.0]


def test_build_regime_weeks_table_distance_and_regime_up():
    df = build_regime_weeks_table(_daily(), weeks=10)

    # MA200 が NaN の週は、離れも regime_up も空
    assert pd.isna(df.loc[0, "ma200_usd"])
    assert pd.isna(df.loc[0, "distance_from_ma200"])
    assert df.loc[0, "regime_up"] is None
    # 線を越える週: 110 / 100 - 1 = 0.10、110 > 100
    assert df.loc[1, "distance_from_ma200"] == pytest.approx(0.10)
    assert df.loc[1, "regime_up"] is True
    # 線を割る週: 95 / 100 - 1 = -0.05、95 > 100 ではない
    assert df.loc[2, "distance_from_ma200"] == pytest.approx(-0.05)
    assert df.loc[2, "regime_up"] is False


def test_build_regime_weeks_table_close_equal_to_ma200_is_not_up():
    daily = _daily()
    daily.loc[pd.Timestamp("2026-11-19"), "Close"] = 100.0

    df = build_regime_weeks_table(daily, weeks=1)

    assert df.loc[0, "distance_from_ma200"] == pytest.approx(0.0)
    assert df.loc[0, "regime_up"] is False


def test_build_regime_weeks_table_keeps_only_last_n_weeks():
    df = build_regime_weeks_table(_daily(), weeks=2)

    assert list(df["week_end"]) == ["2026-11-13", "2026-11-19"]


def test_build_regime_weeks_table_skips_bars_without_close_and_handles_tz():
    daily = _daily()
    daily.loc[pd.Timestamp("2026-11-19"), "Close"] = np.nan
    daily.index = daily.index.tz_localize("America/New_York")

    df = build_regime_weeks_table(daily, weeks=1)

    # 終値の欠けた 11-19 の足は使わず、その週の前の足（11-18、値は 1.0）を週の最後の足にする
    assert list(df["week_end"]) == ["2026-11-18"]
    assert df.loc[0, "close_usd"] == 1.0


def test_build_regime_weeks_table_empty_input():
    df = build_regime_weeks_table(
        pd.DataFrame(columns=["Close", "MA200", "ATR14"], index=pd.DatetimeIndex([])), weeks=4
    )

    assert df.empty
    assert list(df.columns) == _WEEK_COLUMNS


class _FakeAdapter:
    calls: list = []

    def get_stock_data(self, symbol, market, start_date, end_date):
        _FakeAdapter.calls.append((symbol, market, start_date, end_date))
        days = pd.bdate_range(end="2026-11-20", periods=260)
        close = pd.Series(np.linspace(100.0, 200.0, len(days)), index=days)
        return pd.DataFrame(
            {"Open": close, "High": close + 1.0, "Low": close - 1.0, "Close": close}
        )


def test_cli_regime_weeks_calls_fetch_and_prints_table(monkeypatch):
    _FakeAdapter.calls = []
    monkeypatch.setattr(run_regime_leverage_trend, "YFinanceMarketDataAdapter", _FakeAdapter)
    monkeypatch.setattr(
        run_regime_leverage_trend,
        "load_regime_leverage_log",
        lambda since=None: pytest.fail("--regime-weeks では記録を読まない"),
    )
    out = StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(
        sys, "argv", ["run_regime_leverage_trend.py", "--regime-weeks", "3", "--format", "csv"]
    )

    run_regime_leverage_trend.main()

    assert len(_FakeAdapter.calls) == 1
    symbol, market, _, _ = _FakeAdapter.calls[0]
    assert market == "us"
    assert symbol == run_regime_leverage_trend.REGIME_LEVERAGE_SYMBOL
    lines = out.getvalue().strip().splitlines()
    assert lines[0] == ",".join(_WEEK_COLUMNS)
    assert len(lines) == 1 + 3
    assert lines[-1].startswith("2026-11-20,")
    assert lines[-1].endswith(",True")


def test_cli_without_regime_weeks_does_not_fetch(monkeypatch):
    _FakeAdapter.calls = []
    monkeypatch.setattr(run_regime_leverage_trend, "YFinanceMarketDataAdapter", _FakeAdapter)
    monkeypatch.setattr(
        run_regime_leverage_trend, "load_regime_leverage_log", lambda since=None: []
    )
    out = StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "argv", ["run_regime_leverage_trend.py", "--format", "csv"])

    run_regime_leverage_trend.main()

    assert _FakeAdapter.calls == []
    assert out.getvalue().strip().splitlines()[0].startswith("date,rows,action,")
