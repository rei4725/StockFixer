"""核の regime の記録が読めない回の、週の成績の us の行のテスト（#3669）。"""

import json
from datetime import date

import pandas as pd
import pytest
from tests.unit.test_paper_weekly_regime_core import _closes, _fetcher, _rows

import src.trading.paper_equity as paper_equity
from src.trading.paper_weekly_regime import CORE_SOURCE, CORE_SOURCE_KEY, build_regime_core_series

_REAL_COMPUTE = paper_equity.compute_weekly_results


def _fake_compute(orders, price_loader, balance, day, fetcher, **kwargs):
    """約定を無しにして、us を核の値で計算する compute_weekly_results の差し替え。"""
    return _REAL_COMPUTE(
        pd.DataFrame(),
        lambda m, s: None,
        balance,
        day,
        _fetcher,
        benchmark_close_loader=_closes,
        regime_core=kwargs.get("regime_core"),
    )


@pytest.fixture
def run(monkeypatch, tmp_path):
    """write_paper_weekly_results を、核が読めるか（readable）を選んで流す。"""
    core = build_regime_core_series(_rows())
    orders = pd.DataFrame([{"market": "jp", "symbol": "7203"}])
    monkeypatch.setattr(paper_equity, "_load_filled_orders", lambda: orders)
    monkeypatch.setattr(paper_equity, "load_cash_events", lambda raise_on_error: [])
    monkeypatch.setattr(paper_equity, "compute_weekly_results", _fake_compute)

    def _run(as_of, readable):
        monkeypatch.setattr(paper_equity, "load_regime_core", lambda: core if readable else None)
        paper_equity.write_paper_weekly_results(as_of, _fetcher, str(tmp_path))

    return _run


def _week(tmp_path, week):
    return json.loads((tmp_path / f"{week}.json").read_text(encoding="utf-8"))


def test_unreadable_run_keeps_core_us_row(run, tmp_path):
    """読めない回に同じ週を書き直しても、核の値で書いた us の行を 0 と null で上書きしない"""
    run(date(2026, 10, 24), True)
    before = _week(tmp_path, "2026-W43")["markets"]["us"]
    assert before[CORE_SOURCE_KEY] == CORE_SOURCE
    run(date(2026, 10, 24), False)
    assert _week(tmp_path, "2026-W43")["markets"]["us"] == before


def test_unreadable_review_keeps_core_us_row(run, tmp_path):
    """読めない回の見直しで jp の欠けの週を計算し直しても、us の核の行を残し jp は書き直す"""
    run(date(2026, 10, 24), True)
    path = tmp_path / "2026-W43.json"
    data = _week(tmp_path, "2026-W43")
    before = data["markets"]["us"]
    data["markets"]["jp"]["excess_return"] = None
    path.write_text(json.dumps(data), encoding="utf-8")
    run(date(2026, 10, 31), False)
    after = _week(tmp_path, "2026-W43")["markets"]
    assert after["jp"]["excess_return"] is not None
    assert after["us"] == before


def test_week_first_written_unreadable_is_filled_on_next_readable_run(run, tmp_path):
    """読めない回に初めて書いた週の us は、次に読めた回に核の値で埋め直す"""
    run(date(2026, 10, 24), False)
    assert _week(tmp_path, "2026-W43")["markets"]["us"].get(CORE_SOURCE_KEY) is None
    run(date(2026, 10, 31), True)
    us = _week(tmp_path, "2026-W43")["markets"]["us"]
    assert us[CORE_SOURCE_KEY] == CORE_SOURCE
    assert us["exposure"] > 0


def test_week_before_core_stays_null(run, tmp_path):
    """核の記録の始まりより前の週は、読めた回でも印が null のまま 0 の行で残す"""
    run(date(2026, 7, 25), False)
    run(date(2026, 10, 24), True)
    us = _week(tmp_path, "2026-W30")["markets"]["us"]
    assert us[CORE_SOURCE_KEY] is None
    assert us["exposure"] == 0
