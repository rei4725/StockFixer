"""核の allocation の部品の欠けと失敗の枝を直に呼ぶテスト（#3674）。"""

import json
from datetime import date, datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.trading import paper_weekly_allocation as mod
from src.trading.paper_weekly_allocation import (
    ALLOCATION_KEY,
    CORES_KEY,
    build_allocation_core_series,
    fill_allocation_weeks,
    load_allocation_core,
)

_EQUITY_PATH = "src.trading.allocation_strategy.equity.get_allocation_equity_curve"
_SNAPSHOTS_PATH = "src.trading.allocation_strategy.repository.list_snapshots"


def _snap(snap_id, when, cash):
    return SimpleNamespace(id=snap_id, executed_at=when, cash_after=cash)


@pytest.fixture
def error_logger(monkeypatch):
    fake = MagicMock()
    monkeypatch.setattr(mod, "logger", fake)
    return fake


# --- load_allocation_core ---


def test_load_returns_series_when_readable(monkeypatch, error_logger):
    """評価額と記録が読めれば系列を返し、評価額は記録の始まりから今日までの長さで読む"""
    days = pd.bdate_range("2026-10-09", "2026-10-15")
    equity = pd.Series([100_000.0 + i for i in range(len(days))], index=days)
    seen = {}

    def fake_equity(port, days):
        seen["port"] = port
        seen["days"] = days
        return equity

    port = object()
    monkeypatch.setattr(_EQUITY_PATH, fake_equity)
    monkeypatch.setattr(_SNAPSHOTS_PATH, lambda: [_snap(1, datetime(2026, 10, 9, 22), 1000.0)])
    core = load_allocation_core(port)
    assert core is not None
    assert seen == {"port": port, "days": 3650}
    pd.testing.assert_series_equal(core.equity, equity)
    assert core.gross.iloc[0] == pytest.approx(99_000.0)
    error_logger.error.assert_not_called()


def test_load_returns_none_when_equity_fails(monkeypatch, error_logger):
    """評価額が読めなければ logger.error を出して None"""

    def broken(port, days):
        raise RuntimeError("no prices")

    monkeypatch.setattr(_EQUITY_PATH, broken)
    monkeypatch.setattr(_SNAPSHOTS_PATH, lambda: [])
    assert load_allocation_core(object()) is None
    error_logger.error.assert_called_once()


def test_load_returns_none_when_snapshots_fail(monkeypatch, error_logger):
    """記録が読めなければ logger.error を出して None"""
    index = pd.bdate_range("2026-10-09", "2026-10-15")
    monkeypatch.setattr(_EQUITY_PATH, lambda port, days: pd.Series(1.0, index=index))

    def broken():
        raise RuntimeError("db down")

    monkeypatch.setattr(_SNAPSHOTS_PATH, broken)
    assert load_allocation_core(object()) is None
    error_logger.error.assert_called_once()


# --- fill_allocation_weeks ---


def _write_week(tmp_path, name, cores=None):
    data = {
        "week": name,
        "start": "2026-10-19",
        "end": "2026-10-23",
        "initial_balance": 1_000_000.0,
        "markets": {"jp": {"exposure": 0.3}},
    }
    if cores is not None:
        data[CORES_KEY] = cores
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path, data


def _row_result(day):
    return {CORES_KEY: {ALLOCATION_KEY: {"exposure": 0.9, "asked": day.isoformat()}}}


def test_fill_missing_dir_does_nothing(tmp_path):
    """置き場が無ければ何もせず返り、置き場も作らない"""
    missing = tmp_path / "missing"
    calls = []
    fill_allocation_weeks(str(missing), lambda day: calls.append(day) or {})
    assert not calls
    assert not missing.exists()


def test_fill_skips_non_week_names(tmp_path):
    """YYYY-Www.json に合わない名前は読まずに飛ばす"""
    names = ["notes.json", "2026-W4.json", "2026-W43.json.bak", "latest.json"]
    for name in names:
        (tmp_path / name).write_text("{not json", encoding="utf-8")
    calls = []
    fill_allocation_weeks(str(tmp_path), lambda day: calls.append(day) or {})
    assert not calls
    for name in names:
        assert (tmp_path / name).read_text(encoding="utf-8") == "{not json"


def test_fill_skips_week_without_cores(tmp_path, error_logger):
    """計算し直した結果に cores の鍵が無い週は書かない"""
    path, _ = _write_week(tmp_path, "2026-W43")
    before = path.read_text(encoding="utf-8")
    calls = []
    fill_allocation_weeks(str(tmp_path), lambda day: calls.append(day) or {"markets": {}})
    assert calls == [date(2026, 10, 24)]
    assert path.read_text(encoding="utf-8") == before
    error_logger.error.assert_not_called()


def test_fill_logs_broken_week_and_continues(tmp_path, error_logger):
    """壊れた JSON の週は logger.error で飛ばし、次の週は続けて埋める"""
    broken = tmp_path / "2026-W42.json"
    broken.write_text("{broken", encoding="utf-8")
    path, old = _write_week(tmp_path, "2026-W43")
    fill_allocation_weeks(str(tmp_path), _row_result)
    error_logger.error.assert_called_once()
    assert "2026-W42.json" in error_logger.error.call_args.args
    assert broken.read_text(encoding="utf-8") == "{broken"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data[CORES_KEY] == {ALLOCATION_KEY: {"exposure": 0.9, "asked": "2026-10-24"}}
    assert data["markets"] == old["markets"]


def test_fill_keeps_other_core_keys(tmp_path):
    """cores にほかの鍵がある週は、その鍵を残して allocation だけを足す"""
    path, old = _write_week(tmp_path, "2026-W43", cores={"regime": {"exposure": 0.4}})
    fill_allocation_weeks(str(tmp_path), _row_result)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data[CORES_KEY] == {
        "regime": {"exposure": 0.4},
        ALLOCATION_KEY: {"exposure": 0.9, "asked": "2026-10-24"},
    }
    assert data["initial_balance"] == old["initial_balance"]


# --- build_allocation_core_series ---


def test_build_strips_timezone_to_day():
    """時差付きの executed_at は時差を外して日にそろえる"""
    snaps = [_snap(1, datetime(2026, 10, 9, 22, 30, tzinfo=timezone.utc), 1000.0)]
    days = pd.bdate_range("2026-10-09", "2026-10-13")
    equity = pd.Series([10_000.0, 10_100.0, 10_200.0], index=days)
    core = build_allocation_core_series(snaps, equity)
    assert core is not None
    assert core.trade_days == (pd.Timestamp("2026-10-09"),)
    assert core.trade_days[0].tzinfo is None
    assert list(core.gross) == [9_000.0, 9_100.0, 9_200.0]


def test_build_uses_last_cash_of_same_day():
    """同じ日に2行あれば、最後の行の現金を使う"""
    snaps = [
        _snap(2, datetime(2026, 10, 9, 20, 0), 3000.0),
        _snap(1, datetime(2026, 10, 9, 10, 0), 1000.0),
    ]
    days = pd.bdate_range("2026-10-09", "2026-10-12")
    equity = pd.Series([10_000.0, 10_500.0], index=days)
    core = build_allocation_core_series(snaps, equity)
    assert core is not None
    assert list(core.gross) == [7_000.0, 7_500.0]
    assert len(core.trade_days) == 2


def test_build_drops_nan_equity():
    """評価額の NaN の日は外す"""
    snaps = [_snap(1, datetime(2026, 10, 9, 22, 0), 1000.0)]
    days = pd.bdate_range("2026-10-09", "2026-10-14")
    equity = pd.Series([10_000.0, float("nan"), 10_200.0, 10_300.0], index=days)
    core = build_allocation_core_series(snaps, equity)
    assert core is not None
    assert list(core.equity.index) == [days[0], days[2], days[3]]
    assert not core.equity.isna().any()
    assert list(core.gross) == [9_000.0, 9_200.0, 9_300.0]


def test_build_all_nan_equity_is_none():
    """評価額がすべて NaN なら None"""
    snaps = [_snap(1, datetime(2026, 10, 9, 22, 0), 1000.0)]
    days = pd.bdate_range("2026-10-09", "2026-10-12")
    assert build_allocation_core_series(snaps, pd.Series([float("nan")] * 2, index=days)) is None


def test_build_without_snapshots_is_none():
    """記録が空なら、評価額があっても None"""
    days = pd.bdate_range("2026-10-09", "2026-10-12")
    assert build_allocation_core_series([], pd.Series([1.0, 2.0], index=days)) is None
