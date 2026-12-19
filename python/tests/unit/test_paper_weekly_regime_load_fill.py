"""paper_weekly_regime の load_regime_core・fill_us_core_weeks・drop_unread_core_mark の枝のテスト（#3690）。"""

import json
from datetime import date, datetime
from types import SimpleNamespace
from unittest import mock

import pandas as pd

from src.trading.paper_weekly_regime import (
    CORE_SOURCE,
    CORE_SOURCE_KEY,
    build_regime_core_series,
    drop_unread_core_mark,
    fill_us_core_weeks,
    load_regime_core,
)

_LOADER = "src.trading.regime_leverage_strategy.repository.load_regime_leverage_log"
_LOGGER = "src.trading.paper_weekly_regime.logger"


def _row(row_id, when, action, shares, spy, equity):
    return SimpleNamespace(
        id=row_id,
        executed_at=when,
        action=action,
        reason="daily_noop",
        shares=shares,
        spy_price_usd=spy,
        usdjpy_rate=150.0,
        equity_now_jpy=equity,
    )


def _rows():
    return [
        _row(1, datetime(2026, 10, 9, 21, 30), "entry", 16, 700.0, 1_000_000.0),
        _row(2, datetime(2026, 10, 12, 22, 30), "noop", 16, 705.0, 1_002_000.0),
        _row(3, datetime(2026, 10, 13, 22, 30), "exit", 0, 690.0, 990_000.0),
    ]


class _CountingCompute:
    """呼ばれた日を数え、印つきの us の行を返す compute_week。"""

    def __init__(self):
        self.days = []

    def __call__(self, day):
        self.days.append(day)
        return {"markets": {"us": {"exposure": 0.5, CORE_SOURCE_KEY: CORE_SOURCE}}}


def _week(week, end, us):
    markets = {"jp": {"exposure": 0.3}}
    if us is not None:
        markets["us"] = us
    return {"week": week, "start": end, "end": end, "markets": markets}


def _write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


# --- load_regime_core ---


def test_load_regime_core_builds_series_from_rows():
    """行を返すと build_regime_core_series と同じ系列を返す"""
    rows = _rows()
    with mock.patch(_LOADER, return_value=rows):
        core = load_regime_core()
    expected = build_regime_core_series(rows)
    assert core is not None and expected is not None
    pd.testing.assert_series_equal(core.equity, expected.equity)
    pd.testing.assert_series_equal(core.gross, expected.gross)
    assert core.trade_days == expected.trade_days


def test_load_regime_core_empty_returns_none():
    """空の記録なら None で、logger.error は出ない"""
    with mock.patch(_LOADER, return_value=[]), mock.patch(_LOGGER) as log:
        assert load_regime_core() is None
    log.error.assert_not_called()


def test_load_regime_core_error_returns_none_and_logs():
    """読みが例外を投げたら None を返し、logger.error を1回出す"""
    with mock.patch(_LOADER, side_effect=RuntimeError("db down")), mock.patch(_LOGGER) as log:
        assert load_regime_core() is None
    assert log.error.call_count == 1


# --- fill_us_core_weeks ---


def test_fill_missing_dir_does_nothing(tmp_path):
    """無いフォルダでは例外が出ず、フォルダも作られない"""
    missing = tmp_path / "none"
    compute = _CountingCompute()
    fill_us_core_weeks(str(missing), compute)
    assert not missing.exists()
    assert compute.days == []


def test_fill_skips_non_week_file(tmp_path):
    """週の名前でないファイルは中身が変わらず、compute_week を呼ばない"""
    path = tmp_path / "summary.json"
    _write(path, _week("summary", "2026-10-23", {"exposure": 0.0}))
    before = path.read_text(encoding="utf-8")
    compute = _CountingCompute()
    fill_us_core_weeks(str(tmp_path), compute)
    assert path.read_text(encoding="utf-8") == before
    assert compute.days == []


def test_fill_skips_marked_week_and_week_without_us(tmp_path):
    """印の済んだ週と us の無い週は中身が変わらず、compute_week を呼ばない"""
    marked = tmp_path / "2026-W43.json"
    no_us = tmp_path / "2026-W44.json"
    null_mark = tmp_path / "2026-W45.json"
    _write(marked, _week("2026-W43", "2026-10-23", {"exposure": 0.2, CORE_SOURCE_KEY: CORE_SOURCE}))
    _write(no_us, _week("2026-W44", "2026-10-30", None))
    _write(null_mark, _week("2026-W45", "2026-11-06", {"exposure": 0.0, CORE_SOURCE_KEY: None}))
    before = {p: p.read_text(encoding="utf-8") for p in (marked, no_us, null_mark)}
    compute = _CountingCompute()
    fill_us_core_weeks(str(tmp_path), compute)
    for p, text in before.items():
        assert p.read_text(encoding="utf-8") == text
    assert compute.days == []


def test_fill_broken_json_logs_and_continues(tmp_path):
    """壊れた JSON の週は logger.error を出し、後の正しい週は埋まる"""
    broken = tmp_path / "2026-W42.json"
    broken.write_text("{not json", encoding="utf-8")
    good = tmp_path / "2026-W43.json"
    _write(good, _week("2026-W43", "2026-10-23", {"exposure": 0.0}))
    compute = _CountingCompute()
    with mock.patch(_LOGGER) as log:
        fill_us_core_weeks(str(tmp_path), compute)
    assert log.error.call_count == 1
    assert log.error.call_args.args[1] == "2026-W42.json"
    assert broken.read_text(encoding="utf-8") == "{not json"
    assert compute.days == [date(2026, 10, 24)]
    data = _read(good)
    assert data["markets"]["us"] == {"exposure": 0.5, CORE_SOURCE_KEY: CORE_SOURCE}
    assert data["markets"]["jp"] == {"exposure": 0.3}


# --- drop_unread_core_mark ---


def _result():
    return {"markets": {"us": {"exposure": 0.4, CORE_SOURCE_KEY: CORE_SOURCE}, "jp": {"x": 1}}}


def test_drop_mark_keeps_when_core_read():
    """核が読めた回は印の欄を残す"""
    core = build_regime_core_series(_rows())
    result = drop_unread_core_mark(_result(), core)
    assert result == _result()


def test_drop_mark_removes_only_mark_when_unread():
    """読めない回は印の欄だけを外し、us のほかの欄と jp は残す"""
    result = drop_unread_core_mark(_result(), None)
    assert result["markets"]["us"] == {"exposure": 0.4}
    assert result["markets"]["jp"] == {"x": 1}


def test_drop_mark_without_us_returns_as_is():
    """markets に us の無い結果はそのまま返る"""
    original = {"markets": {"jp": {"x": 1}}}
    result = drop_unread_core_mark({"markets": {"jp": {"x": 1}}}, None)
    assert result == original
    assert drop_unread_core_mark({}, None) == {}
