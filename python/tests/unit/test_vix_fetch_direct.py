"""vix_fetch の取り方の枝を直に通すテスト（#3624）。

_fetch_raw_vix_close と _fetch_lag1_vix を直に呼び、Close の列の欠け・全部 NaN・
最後の日の NaN・行の有無を確かめる。fetch_latest_vix の古さの5営業日と6営業日の境は、
今日を固定した datetime の代わりで確かめる。実の yfinance と DB には出ない。
"""

from contextlib import contextmanager
from datetime import date, datetime, timezone
from typing import Iterator, Optional
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.trading import vix_fetch

# 今日を水曜日に固定する。5営業日前は前の週の水曜日、6営業日前は前の週の火曜日
_FIXED_TODAY = date(2026, 12, 16)


class _FixedDatetime(datetime):
    """now だけを固定の今日に差し替えた datetime の代わり。"""

    @classmethod
    def now(cls, tz=None):  # type: ignore[override]
        return datetime(2026, 12, 16, 12, 0, tzinfo=tz or timezone.utc)


def _ticker_returning(hist: Optional[pd.DataFrame]) -> MagicMock:
    ticker = MagicMock()
    ticker.history.return_value = hist
    return ticker


@contextmanager
def _fake_connection(row: object) -> Iterator[MagicMock]:
    con = MagicMock()
    con.execute.return_value.fetchone.return_value = row
    yield con


# --- _fetch_raw_vix_close ---------------------------------------------------


def test_raw_vix_close_returns_none_when_history_is_none():
    with patch.object(vix_fetch.yf, "Ticker", return_value=_ticker_returning(None)):
        assert vix_fetch._fetch_raw_vix_close() is None


def test_raw_vix_close_returns_none_when_close_column_missing():
    hist = pd.DataFrame(
        {"Open": [20.0, 21.0]},
        index=pd.to_datetime(["2026-12-14", "2026-12-15"]),
    )
    with patch.object(vix_fetch.yf, "Ticker", return_value=_ticker_returning(hist)):
        assert vix_fetch._fetch_raw_vix_close() is None


def test_raw_vix_close_returns_none_when_all_close_is_nan():
    hist = pd.DataFrame(
        {"Close": [np.nan, np.nan]},
        index=pd.to_datetime(["2026-12-14", "2026-12-15"]),
    )
    with patch.object(vix_fetch.yf, "Ticker", return_value=_ticker_returning(hist)):
        assert vix_fetch._fetch_raw_vix_close() is None


def test_raw_vix_close_skips_last_nan_and_returns_previous_day():
    hist = pd.DataFrame(
        {"Close": [18.5, 22.25, np.nan]},
        index=pd.to_datetime(["2026-12-11", "2026-12-14", "2026-12-15"]),
    )
    with patch.object(vix_fetch.yf, "Ticker", return_value=_ticker_returning(hist)):
        result = vix_fetch._fetch_raw_vix_close()
    assert result == (22.25, date(2026, 12, 14))
    assert isinstance(result[0], float)


# --- _fetch_lag1_vix --------------------------------------------------------


def test_lag1_vix_returns_none_when_no_row():
    with patch.object(vix_fetch, "_db_connection", lambda: _fake_connection(None)):
        assert vix_fetch._fetch_lag1_vix() is None


def test_lag1_vix_returns_value_and_date_when_row_exists():
    row = (np.float64(19.75), pd.Timestamp("2026-12-15"))
    with patch.object(vix_fetch, "_db_connection", lambda: _fake_connection(row)):
        result = vix_fetch._fetch_lag1_vix()
    assert result == (19.75, date(2026, 12, 15))
    assert isinstance(result[0], float)


# --- fetch_latest_vix の古さの境 ------------------------------------------------


@pytest.mark.parametrize(
    ("as_of", "expected_age", "expected"),
    [
        (date(2026, 12, 9), 5, 21.5),  # ちょうど5営業日前は値を返す
        (date(2026, 12, 8), 6, None),  # 6営業日前は古すぎるので None
    ],
)
def test_fetch_latest_vix_stale_boundary(as_of, expected_age, expected):
    assert int(np.busday_count(as_of, _FIXED_TODAY)) == expected_age
    with (
        patch.object(vix_fetch, "datetime", _FixedDatetime),
        patch.object(vix_fetch, "_fetch_raw_vix_close", return_value=(21.5, as_of)),
        patch.object(vix_fetch, "_fetch_lag1_vix") as lag1,
    ):
        assert vix_fetch.fetch_latest_vix() == expected
    lag1.assert_not_called()
