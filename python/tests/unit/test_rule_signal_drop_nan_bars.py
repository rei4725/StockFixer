"""ルールのシグナルの道で、四本値の欠けた足を指標とルールの前に落とす（#3055）。

yfinance は出来高だけある行（四本値が NaN）を返すことがある。前の日にその行があると
VolatilityBreakoutRule の前の日の終値が NaN になり、今日のシグナルが黙って HOLD になる。
本物の YFinanceMarketDataAdapter を通し、yf_client.download だけをモックにする。
"""

from __future__ import annotations

from datetime import date
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.infrastructure.yfinance_market_data_adapter import YFinanceMarketDataAdapter
from src.rule_engine.pipeline import _get_today_signal

_SIGNAL_DATE = date(2024, 5, 31)
_DOWNLOAD = "src.market_data.yf_client.download"


def _adapter() -> YFinanceMarketDataAdapter:
    with patch("src.infrastructure.yfinance_market_data_adapter.YFinanceDataSource"):
        return YFinanceMarketDataAdapter()


def _bars(n: int = 90) -> pd.DataFrame:
    """ゆるく上がる足の最後の日に大きく下げる（volatility_breakout の SELL）。"""
    rng = np.random.default_rng(3055)
    close = 1000 + np.cumsum(rng.normal(1.0, 5.0, n))
    close[-1] = close[-2] - 120.0
    return pd.DataFrame(
        {
            "Open": close - 2,
            "High": close + 8,
            "Low": close - 8,
            "Close": close,
            "Volume": np.full(n, 500_000, dtype=float),
        },
        index=pd.bdate_range(end=_SIGNAL_DATE, periods=n),
    )


def _with_nan_row(df: pd.DataFrame, pos: int) -> pd.DataFrame:
    out = df.copy()
    for col in ("Open", "High", "Low", "Close"):
        out.iloc[pos, out.columns.get_loc(col)] = np.nan
    return out


def _signal(raw: pd.DataFrame, reasons: list[str] | None = None):
    with patch(_DOWNLOAD, return_value=raw):
        return _get_today_signal(
            "jp", "1570", "volatility_breakout", _adapter(), _SIGNAL_DATE, reasons=reasons
        )


def test_prev_day_nan_bar_gives_same_signal_as_bars_without_it():
    full = _bars()
    with_nan = _with_nan_row(full, -2)
    without_row = full.drop(index=full.index[-2])

    expected = _signal(without_row)
    assert expected is not None
    assert expected[0] == -1

    assert _signal(with_nan) == expected


def test_last_bar_nan_is_still_unavailable():
    reasons: list[str] = []
    assert _signal(_with_nan_row(_bars(), -1), reasons) is None
    assert reasons == ["終値の欠け"]


def test_clean_bars_are_unchanged():
    full = _bars()
    signal, price = _signal(full)
    assert signal == -1
    assert price == float(full["Close"].iloc[-1])
