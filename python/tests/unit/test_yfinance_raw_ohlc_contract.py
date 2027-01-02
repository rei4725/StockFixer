"""入れてある yfinance が、auto_adjust=False で Yahoo の四本値をそのまま返すことの確かめ（#3955）

Yahoo の応答だけを作り物にし、yf.download の中の処理は本物を通す。Yahoo の四本値は分割の調整が
済んだ値で来る前提で、yfinance が分割をもう一度当てないこと（分割の直しと二重にならないこと）と、
auto_adjust=True との違いが Adj Close と Close の比（配当の分）だけであることを見る。
"""

from typing import Any
from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.market_data import yf_client

_DAYS = pd.DatetimeIndex(["2026-03-13 09:00", "2026-03-16 09:00", "2026-03-17 09:00"]).tz_localize(
    "Asia/Tokyo"
)
_STAMPS = [int(ts.timestamp()) for ts in _DAYS]
_QUOTE = {
    "open": [985.0, 990.0, 975.0],
    "high": [995.0, 1010.0, 980.0],
    "low": [975.0, 960.0, 970.0],
    "close": [985.0, 1000.0, 975.0],
    "volume": [1000, 1000, 1000],
}
_ADJ_CLOSE = [985.0 * 0.985, 1000.0 * 0.985, 975.0]


def _chart() -> dict[str, Any]:
    """3-16 に 1:2 の分割、3-17 に配当の権利落ちがある3日分の応答"""
    return {
        "chart": {
            "error": None,
            "result": [
                {
                    "meta": {
                        "currency": "JPY",
                        "symbol": "7203.T",
                        "exchangeName": "JPX",
                        "instrumentType": "EQUITY",
                        "exchangeTimezoneName": "Asia/Tokyo",
                        "timezone": "JST",
                        "gmtoffset": 32400,
                        "regularMarketTime": _STAMPS[-1] + 23400,
                        "regularMarketPrice": 975.0,
                        "priceHint": 2,
                        "dataGranularity": "1d",
                        "range": "5d",
                        "validRanges": ["1d", "5d", "max"],
                    },
                    "timestamp": _STAMPS,
                    "events": {
                        "dividends": {
                            str(_STAMPS[2]): {"amount": 15.0, "date": _STAMPS[2]},
                        },
                        "splits": {
                            str(_STAMPS[1]): {
                                "date": _STAMPS[1],
                                "numerator": 2.0,
                                "denominator": 1.0,
                                "splitRatio": "2:1",
                            }
                        },
                    },
                    "indicators": {"quote": [_QUOTE], "adjclose": [{"adjclose": _ADJ_CLOSE}]},
                }
            ],
        }
    }


@pytest.fixture(autouse=True)
def _fake_yahoo(monkeypatch):
    response = MagicMock(status_code=200, text="{}")
    response.json.side_effect = _chart
    for name in ("get", "cache_get"):
        monkeypatch.setattr(f"yfinance.data.YfData.{name}", lambda *_a, **_k: response)
    monkeypatch.setattr("yfinance.base.TickerBase._get_ticker_tz", lambda *_a, **_k: "Asia/Tokyo")


def test_raw_download_returns_yahoo_quotes_untouched():
    bars = yf_client.download("7203.T", period="5d", auto_adjust=False)
    for column in ("Open", "High", "Low", "Close"):
        assert list(bars[column]) == pytest.approx(_QUOTE[column.lower()])
    assert list(bars["Adj Close"]) == pytest.approx(_ADJ_CLOSE)


def test_adjusted_download_differs_only_by_adj_close_ratio():
    bars = yf_client.download("7203.T", period="5d")
    ratio = [a / c for a, c in zip(_ADJ_CLOSE, _QUOTE["close"])]
    for column in ("Open", "High", "Low", "Close"):
        expected = [v * r for v, r in zip(_QUOTE[column.lower()], ratio)]
        assert list(bars[column]) == pytest.approx(expected)
    assert "Adj Close" not in bars.columns
