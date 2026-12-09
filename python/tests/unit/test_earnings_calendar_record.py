"""#2863: 決算日の取り直しの段の内訳を results/earnings_calendar に残すテスト"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.market_data.event_calendar import (
    EarningsRefreshResult,
    pop_last_refresh_result,
    refresh_event_calendars,
)
from src.orchestration.jobs.earnings_calendar_record import write_earnings_calendar_record
from src.orchestration.jobs.earnings_calendar_stage import refresh_earnings_calendar_stage

_MOD = "src.market_data.event_calendar"
_REC = "src.orchestration.jobs.earnings_calendar_record"


def _task(market: str, symbol: str) -> SimpleNamespace:
    return SimpleNamespace(market=market, symbol=symbol)


@pytest.fixture
def record_dir(tmp_path, monkeypatch) -> Path:
    out = tmp_path / "earnings_calendar"
    monkeypatch.setattr(f"{_REC}.get_earnings_calendar_record_dir", lambda: str(out))
    return out


def _only_record(record_dir: Path) -> dict:
    files = sorted(record_dir.glob("*.json"))
    assert len(files) == 1
    return json.loads(files[0].read_text(encoding="utf-8"))


def _fetch(market: str, symbol: str) -> pd.DatetimeIndex:
    if symbol == "9984":
        return pd.DatetimeIndex([])
    return pd.DatetimeIndex(["2026-11-10"])


@patch(f"{_MOD}.bulk_upsert")
@patch(f"{_MOD}._db_connection")
@patch(f"{_MOD}._fetch_event_dates_from_yfinance", side_effect=_fetch)
def test_stage_records_targets_saved_empty_failed(mock_fetch, mock_conn, mock_upsert, record_dir):
    """対象3のうち1つが取れず1つが書けなかった回の内訳を書く"""
    mock_conn.return_value.__enter__.return_value = MagicMock()

    def _upsert(con, table, df, **kwargs):
        if list(df["symbol"]) == ["6758"]:
            raise RuntimeError("db down")

    mock_upsert.side_effect = _upsert

    refresh_earnings_calendar_stage([_task("jp", "7203"), _task("jp", "9984"), _task("jp", "6758")])

    rec = _only_record(record_dir)
    assert rec["targets"] == 3
    assert rec["saved"] == 1
    assert rec["empty"] == ["9984"]
    assert rec["empty_count"] == 1
    assert rec["failed"] == ["6758"]
    assert rec["failed_count"] == 1
    assert rec["error"] is None
    assert rec["recorded_at"]


def test_stage_records_error_when_whole_stage_fails(record_dir):
    """段ごと落ちた回は例外の文を書き、段は例外を外に出さない"""
    with patch(
        f"{_MOD}.refresh_event_calendars",
        side_effect=TypeError("Cannot compare tz-naive and tz-aware timestamps"),
    ):
        refresh_earnings_calendar_stage([_task("jp", "7203")])

    rec = _only_record(record_dir)
    assert rec["error"] == "Cannot compare tz-naive and tz-aware timestamps"
    assert rec["targets"] is None
    assert rec["saved"] is None
    assert rec["empty"] is None
    assert rec["failed"] is None


@patch(f"{_MOD}.bulk_upsert")
@patch(f"{_MOD}._db_connection")
@patch(f"{_MOD}._fetch_event_dates_from_yfinance", side_effect=_fetch)
def test_stage_survives_record_write_failure(mock_fetch, mock_conn, mock_upsert, record_dir):
    """記録の書き出しが落ちても段は投げず、earnings_calendar への書き込みと返り値は変わらない"""
    mock_conn.return_value.__enter__.return_value = MagicMock()
    returned: list[int] = []

    def _spy(tasks):
        saved = refresh_event_calendars(tasks)
        returned.append(saved)
        return saved

    with (
        patch(f"{_REC}.write_json_atomic", side_effect=OSError("disk full")),
        patch(f"{_REC}.logger") as rec_logger,
        patch(f"{_MOD}.refresh_event_calendars", side_effect=_spy),
    ):
        refresh_earnings_calendar_stage([_task("jp", "7203")])

    assert returned == [1]
    df = mock_upsert.call_args.args[2]
    assert mock_upsert.call_args.args[1] == "earnings_calendar"
    assert list(df["symbol"]) == ["7203"]
    assert list(df["event_date"]) == ["2026-11-10"]
    assert rec_logger.error.called
    assert not list(record_dir.glob("*.json"))


@patch(f"{_MOD}.bulk_upsert")
@patch(f"{_MOD}._db_connection")
@patch(f"{_MOD}._fetch_event_dates_from_yfinance", side_effect=_fetch)
def test_refresh_keeps_int_return_and_exposes_detail(mock_fetch, mock_conn, mock_upsert):
    mock_conn.return_value.__enter__.return_value = MagicMock()

    saved = refresh_event_calendars([_task("jp", "7203"), _task("jp", "9984"), _task("us", "AAPL")])

    assert saved == 1
    assert isinstance(saved, int)
    assert pop_last_refresh_result() == EarningsRefreshResult(
        targets=2, saved=1, empty=["9984"], failed=[]
    )
    assert pop_last_refresh_result() is None


def test_record_file_name_keeps_two_runs_of_same_day(tmp_path):
    result = EarningsRefreshResult(targets=1, saved=1)
    first = write_earnings_calendar_record(
        result, out_dir=str(tmp_path), now=datetime(2026, 12, 8, 13, 0, tzinfo=timezone.utc)
    )
    second = write_earnings_calendar_record(
        result, out_dir=str(tmp_path), now=datetime(2026, 12, 8, 14, 0, tzinfo=timezone.utc)
    )

    assert first is not None and second is not None
    assert first != second
    assert Path(first).name.startswith("2026-12-08_22")
    assert len(list(tmp_path.glob("*.json"))) == 2
