"""market_data/pipeline.py の _warmup_bars を直に確かめる（#2683）。

週足・月足の暖めの足を DB から読む日の範囲と、読めないときに None に倒す枝を留める。
"""

from unittest.mock import MagicMock, patch

import pandas as pd

from src.market_data import pipeline
from src.market_data.pipeline import _MTF_WARMUP_DAYS, _warmup_bars

_DB = "src.market_data.pipeline.get_raw_ohlcv_from_db"


def _daily(dates: list[str]) -> pd.DataFrame:
    # 終値は分割の段差の線（#3252）に当たらない値にする
    return pd.DataFrame({"Close": range(100, 100 + len(dates))}, index=pd.DatetimeIndex(dates))


def test_warmup_days_is_five_years() -> None:
    assert _MTF_WARMUP_DAYS == 1825


def test_reads_range_before_first_bar_and_returns_db_frame() -> None:
    # 並びが崩れていても index の最小の日を窓の最初の足とする
    df = _daily(["2026-03-03", "2026-03-02", "2026-03-04"])
    warm = _daily(["2021-03-02", "2026-03-01"])
    with patch(_DB, return_value=warm) as db:
        got = _warmup_bars("jp", "7203", df)
    db.assert_called_once_with("jp", "7203", "2021-03-03", "2026-03-01")
    assert got is warm


def test_range_crosses_leap_day() -> None:
    # 2020-02-29 と 2024-02-29 を挟む 1825 日前（暦の5年ではなく日数で引く）
    df = _daily(["2025-01-01"])
    with patch(_DB, return_value=None) as db:
        got = _warmup_bars("us", "AAPL", df)
    db.assert_called_once_with("us", "AAPL", "2020-01-03", "2024-12-31")
    assert got is None


def test_none_frame_returns_none_without_db() -> None:
    with patch(_DB) as db:
        assert _warmup_bars("jp", "7203", None) is None  # type: ignore[arg-type]
    db.assert_not_called()


def test_empty_frame_returns_none_without_db() -> None:
    df = pd.DataFrame({"Close": []}, index=pd.DatetimeIndex([]))
    with patch(_DB) as db:
        assert _warmup_bars("jp", "7203", df) is None
    db.assert_not_called()


def test_non_datetime_index_returns_none_without_db() -> None:
    df = pd.DataFrame({"Close": [1.0, 2.0]}, index=[0, 1])
    with patch(_DB) as db:
        assert _warmup_bars("jp", "7203", df) is None
    db.assert_not_called()


def test_db_error_returns_none_and_logs_error() -> None:
    df = _daily(["2026-03-02"])
    fake_logger = MagicMock()
    with (
        patch(_DB, side_effect=RuntimeError("db down")) as db,
        patch.object(pipeline, "logger", fake_logger),
    ):
        got = _warmup_bars("jp", "7203", df)
    assert got is None
    db.assert_called_once()
    fake_logger.error.assert_called_once()
    args, kwargs = fake_logger.error.call_args
    assert "jp/7203" in args[0]
    assert "db down" in args[0]
    assert kwargs.get("exc_info") is True
