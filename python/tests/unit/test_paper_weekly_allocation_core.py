"""週の成績に、核の allocation の紙の評価額の行を足す道のテスト（#3660）。"""

import json
from datetime import date, datetime
from types import SimpleNamespace

import pandas as pd

from src.trading.paper_equity import compute_weekly_results
from src.trading.paper_weekly_allocation import (
    ALLOCATION_KEY,
    ALLOCATION_SOURCE,
    CORES_KEY,
    build_allocation_core_series,
    fill_allocation_weeks,
)


def _snap(snap_id, when, tqqq, shy, cash):
    return SimpleNamespace(
        id=snap_id, executed_at=when, tqqq_qty_after=tqqq, shy_qty_after=shy, cash_after=cash
    )


def _core():
    # 2026-10-09 に建て、10-28 に釣り合わせる。評価額は日ごとに上下させる
    snapshots = [
        _snap(1, datetime(2026, 10, 9, 22, 0), 100, 200, 1000.0),
        _snap(2, datetime(2026, 10, 28, 22, 0), 90, 220, 1500.0),
    ]
    days = pd.bdate_range("2026-10-09", "2026-11-13")
    values = [100_000.0 + (i % 5) * 800 - i * 100 for i in range(len(days))]
    return build_allocation_core_series(snapshots, pd.Series(values, index=days))


def _fetcher(ticker, start, end):
    return {"total_return": 0.01, "start": start}


def _closes(ticker, start, end):
    days = pd.bdate_range("2026-09-01", "2026-12-31")
    return pd.Series([100.0 + i for i in range(len(days))], index=days)


def _result(as_of, core):
    return compute_weekly_results(
        pd.DataFrame(),
        lambda m, s: None,
        1_000_000.0,
        as_of,
        _fetcher,
        benchmark_close_loader=_closes,
        allocation_core=core,
    )


def test_held_week_has_exposure_and_drawdown():
    """allocation が持つ週の行は投資比率が 0 でなく、落ち込みと年率は null でない"""
    result = _result(date(2026, 10, 24), _core())
    row = result[CORES_KEY][ALLOCATION_KEY]
    assert row["exposure"] is not None and row["exposure"] > 0
    assert row["max_exposure"] >= row["exposure"]
    assert row["max_drawdown"] is not None
    assert row["annualized_return"] is not None
    assert row["source"] == ALLOCATION_SOURCE
    assert row["benchmark_max_drawdown"] is not None
    # jp と us の行は市場の鍵のまま、allocation を市場として数えない
    assert set(result["markets"]) == {"jp", "us"}
    assert result["markets"]["us"]["exposure"] == 0


def test_week_counts_rebalance_as_fill():
    """週の中の釣り合わせの行を約定として数える"""
    row = _result(date(2026, 10, 31), _core())[CORES_KEY][ALLOCATION_KEY]
    assert row["fills"] == 1


def test_week_before_record_is_null():
    """記録の始まりより前の週は allocation を null にする"""
    result = _result(date(2026, 10, 10), _core())
    assert result[CORES_KEY] == {ALLOCATION_KEY: None}


def test_without_core_has_no_key():
    """allocation を渡さなければ、週の成績は今までの形のまま"""
    assert CORES_KEY not in _result(date(2026, 10, 24), None)


def _old_week(tmp_path, name, start, end):
    old = {
        "week": name,
        "start": start,
        "end": end,
        "initial_balance": 1_000_000.0,
        "markets": {"jp": {"exposure": 0.3}, "us": {"exposure": 0.0}},
    }
    (tmp_path / f"{name}.json").write_text(json.dumps(old), encoding="utf-8")
    return old


def test_fill_allocation_weeks_adds_only_key(tmp_path):
    """印の無い週のファイルは allocation の鍵だけを足し、jp・us・元手は残す"""
    old = _old_week(tmp_path, "2026-W43", "2026-10-19", "2026-10-23")
    core = _core()
    fill_allocation_weeks(str(tmp_path), lambda day: _result(day, core))
    data = json.loads((tmp_path / "2026-W43.json").read_text(encoding="utf-8"))
    assert data["markets"] == old["markets"]
    assert data["initial_balance"] == 1_000_000.0
    assert data[CORES_KEY][ALLOCATION_KEY]["exposure"] > 0


def test_fill_allocation_weeks_marks_week_before_record(tmp_path):
    """記録の前の週は鍵を null で足すだけにする"""
    old = _old_week(tmp_path, "2026-W30", "2026-07-20", "2026-07-24")
    core = _core()
    fill_allocation_weeks(str(tmp_path), lambda day: _result(day, core))
    data = json.loads((tmp_path / "2026-W30.json").read_text(encoding="utf-8"))
    assert data == {**old, CORES_KEY: {ALLOCATION_KEY: None}}


def test_fill_allocation_weeks_keeps_filled_week(tmp_path):
    """鍵のある週は計算し直さない"""
    old = _old_week(tmp_path, "2026-W43", "2026-10-19", "2026-10-23")
    old[CORES_KEY] = {ALLOCATION_KEY: {"exposure": 0.5}}
    (tmp_path / "2026-W43.json").write_text(json.dumps(old), encoding="utf-8")
    calls = []
    fill_allocation_weeks(str(tmp_path), lambda day: calls.append(day) or {})
    assert not calls


def test_build_series_empty():
    """スナップショットか評価額が無ければ None"""
    assert build_allocation_core_series([], pd.Series(dtype=float)) is None
