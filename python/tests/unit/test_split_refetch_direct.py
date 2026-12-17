"""
split_refetch.py の refetch_full_history・_db_oldest_day・split_residual_steps・
log_bar_repairs の直のテスト（#3512）

DB もネットも使わず、小さな DataFrame と偽の関数で確かめる。
"""

import logging
from typing import List, Optional, Tuple

import pandas as pd
import pytest

from src.market_data import split_refetch
from src.market_data.split_refetch import (
    _db_oldest_day,
    log_bar_repairs,
    record_bar_repairs,
    refetch_full_history,
    reset_bar_repairs,
    split_residual_steps,
)

_LOGGER = "src.market_data.split_refetch"
_FAILED = "株式分割の取り直しに失敗したため特徴量生成をスキップ"
_NEWER = "取り直した足が DB の最古の足より新しく"
_RESIDUAL = "分割の記録が無い段差は本当の値動きとして特徴量を作る"
_REPAIRED = "途中の足を取り直した足で直す"


@pytest.fixture(autouse=True)
def _clean_repairs():
    reset_bar_repairs()
    yield
    reset_bar_repairs()


def _bars(days: List[str], close: Optional[List[float]] = None) -> pd.DataFrame:
    values = close if close is not None else [100.0] * len(days)
    return pd.DataFrame({"Close": values}, index=pd.DatetimeIndex(days))


def _messages(caplog, level: int, text: str) -> List[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == _LOGGER and r.levelno == level and text in r.getMessage()
    ]


class _FakeSource:
    def __init__(self, result: Optional[pd.DataFrame]):
        self.result = result
        self.calls: List[Tuple] = []

    def get_stock_data(self, *args):
        self.calls.append(args)
        return self.result


class _Recorder:
    def __init__(self, result: Optional[pd.DataFrame]):
        self.result = result
        self.calls: List[Tuple] = []

    def __call__(self, *args):
        self.calls.append(args)
        return self.result


def _never_fetch(*args):
    raise AssertionError(f"fetch_stock_data を呼んではならない: {args}")


def _refetch(data_source=None, fetch=_never_fetch, load_db_bars=None):
    return refetch_full_history(
        "us",
        "AAPL",
        "AAPL.T",
        "2024-01-01",
        "2024-06-01",
        "比 2.0",
        data_source,
        fetch,
        load_db_bars,
    )


# --- 1. refetch_full_history ---


def test_data_source_is_called_with_symbol_market_start_end():
    fetched = _bars(["2024-01-02", "2024-01-03"])
    source = _FakeSource(fetched)

    result = _refetch(data_source=source)

    assert source.calls == [("AAPL", "us", "2024-01-01", "2024-06-01")]
    assert result is fetched


def test_without_data_source_fetch_stock_data_gets_market_ticker_start_end():
    fetched = _bars(["2024-01-02"])
    fetch = _Recorder(fetched)

    result = _refetch(fetch=fetch)

    assert fetch.calls == [("us", "AAPL.T", "2024-01-01", "2024-06-01")]
    assert result is fetched


def test_fetch_start_moves_back_to_db_oldest_day():
    load = _Recorder(_bars(["2023-06-02", "2023-06-01", "2023-12-29"]))
    fetch = _Recorder(_bars(["2023-06-01", "2024-01-02"]))

    _refetch(fetch=fetch, load_db_bars=load)

    assert load.calls == [("us", "AAPL", None, "2024-01-01")]
    assert fetch.calls == [("us", "AAPL.T", "2023-06-01", "2024-06-01")]


@pytest.mark.parametrize(
    "db_bars",
    [None, _bars([]), _bars(["2024-02-01"])],
    ids=["no-db-bars", "empty-db-bars", "db-oldest-after-start"],
)
def test_fetch_start_stays_start_date(db_bars):
    fetch = _Recorder(_bars(["2024-01-02"]))

    _refetch(fetch=fetch, load_db_bars=_Recorder(db_bars))

    assert fetch.calls == [("us", "AAPL.T", "2024-01-01", "2024-06-01")]


def test_fetch_start_stays_start_date_without_loader():
    fetch = _Recorder(_bars(["2024-01-02"]))

    _refetch(fetch=fetch, load_db_bars=None)

    assert fetch.calls[0][2] == "2024-01-01"


@pytest.mark.parametrize("fetched", [None, _bars([])], ids=["none", "empty"])
def test_failed_refetch_returns_none_with_warning(caplog, fetched):
    with caplog.at_level(logging.INFO, logger=_LOGGER):
        result = _refetch(fetch=_Recorder(fetched))

    assert result is None
    assert len(_messages(caplog, logging.WARNING, _FAILED)) == 1
    assert "us/AAPL" in _messages(caplog, logging.WARNING, _FAILED)[0]


def test_fetched_first_day_newer_than_db_oldest_warns_once_and_returns_bars(caplog):
    load = _Recorder(_bars(["2023-06-01"]))
    fetched = _bars(["2023-06-05", "2024-01-02"])

    with caplog.at_level(logging.INFO, logger=_LOGGER):
        result = _refetch(fetch=_Recorder(fetched), load_db_bars=load)

    assert result is fetched
    warned = _messages(caplog, logging.WARNING, _NEWER)
    assert len(warned) == 1
    assert "2023-06-01～2023-06-05" in warned[0]
    assert "us/AAPL" in warned[0]


@pytest.mark.parametrize("first_day", ["2023-06-01", "2023-05-31"], ids=["same-day", "older-day"])
def test_fetched_first_day_not_newer_than_db_oldest_does_not_warn(caplog, first_day):
    load = _Recorder(_bars(["2023-06-01"]))
    fetched = _bars([first_day, "2024-01-02"])

    with caplog.at_level(logging.INFO, logger=_LOGGER):
        result = _refetch(fetch=_Recorder(fetched), load_db_bars=load)

    assert result is fetched
    assert _messages(caplog, logging.WARNING, _NEWER) == []
    assert _messages(caplog, logging.WARNING, _FAILED) == []


# --- 2. _db_oldest_day ---


def test_db_oldest_day_without_loader_is_none():
    assert _db_oldest_day("us", "AAPL", "2024-01-01", None) is None


@pytest.mark.parametrize("db_bars", [None, _bars([])], ids=["none", "empty"])
def test_db_oldest_day_without_bars_is_none(db_bars):
    load = _Recorder(db_bars)

    assert _db_oldest_day("us", "AAPL", "2024-01-01", load) is None
    assert load.calls == [("us", "AAPL", None, "2024-01-01")]


def test_db_oldest_day_returns_oldest_day():
    load = _Recorder(_bars(["2023-07-03", "2023-06-01", "2023-06-02"]))

    assert _db_oldest_day("us", "AAPL", "2024-01-01", load) == "2023-06-01"


def test_db_oldest_day_with_tz_index_uses_exchange_day():
    index = pd.DatetimeIndex(["2023-06-01 00:00", "2023-06-02 00:00"]).tz_localize("Asia/Tokyo")
    db_bars = pd.DataFrame({"Close": [100.0, 101.0]}, index=index)

    assert _db_oldest_day("jp", "7203", "2024-01-01", _Recorder(db_bars)) == "2023-06-01"


# --- 3. split_residual_steps ---


def _window_with_steps() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """6本目に比 0.5 の段差（分割の記録あり）、21本目に比 0.4 の段差（記録なし）。"""
    days = pd.bdate_range("2024-01-01", periods=40)
    close = [100.0] * 5 + [50.0] * 15 + [20.0] * 20
    df = pd.DataFrame({"Close": close}, index=days)
    splits = [0.0] * 40
    splits[5] = 2.0
    full = pd.DataFrame({"Close": close, "Stock Splits": splits}, index=days)
    return df, full


def test_split_residual_steps_all_near_split_records_returns_all_without_info(caplog):
    df, full = _window_with_steps()
    df, full = df.iloc[:20], full.iloc[:20]

    with caplog.at_level(logging.INFO, logger=_LOGGER):
        steps = split_residual_steps("us", "AAPL", df, full)

    assert steps == [("2024-01-08", 0.5)]
    assert _messages(caplog, logging.INFO, _RESIDUAL) == []


def test_split_residual_steps_drops_steps_without_record_and_logs_them(caplog):
    df, full = _window_with_steps()

    with caplog.at_level(logging.INFO, logger=_LOGGER):
        steps = split_residual_steps("us", "AAPL", df, full)

    assert steps == [("2024-01-08", 0.5)]
    logged = _messages(caplog, logging.INFO, _RESIDUAL)
    assert len(logged) == 1
    assert "us/AAPL" in logged[0]
    assert "('2024-01-29', 0.4)" in logged[0]
    assert "2024-01-08" not in logged[0]


def test_split_residual_steps_without_steps_is_empty(caplog):
    days = pd.bdate_range("2024-01-01", periods=10)
    df = pd.DataFrame({"Close": [100.0] * 10}, index=days)
    full = df.assign(**{"Stock Splits": 0.0})

    with caplog.at_level(logging.INFO, logger=_LOGGER):
        steps = split_residual_steps("us", "AAPL", df, full)

    assert steps == []
    assert _messages(caplog, logging.INFO, _RESIDUAL) == []


# --- 4. log_bar_repairs ---


def test_log_bar_repairs_without_records_logs_nothing(caplog):
    with caplog.at_level(logging.INFO, logger=_LOGGER):
        log_bar_repairs()

    assert _messages(caplog, logging.INFO, _REPAIRED) == []


def test_log_bar_repairs_logs_counts_by_day_in_order_and_clears(caplog):
    record_bar_repairs("us", "AAPL", _bars(["2024-01-04", "2024-01-03"]))
    record_bar_repairs("jp", "7203", _bars(["2024-01-03"]))

    with caplog.at_level(logging.INFO, logger=_LOGGER):
        log_bar_repairs()
        first = _messages(caplog, logging.INFO, _REPAIRED)
        caplog.clear()
        log_bar_repairs()
        second = _messages(caplog, logging.INFO, _REPAIRED)

    assert first == [
        "途中の足を取り直した足で直す: 2銘柄（日付ごとの銘柄の数 2024-01-03: 2、2024-01-04: 1）"
    ]
    assert second == []
    assert split_refetch._repaired_days == {}
