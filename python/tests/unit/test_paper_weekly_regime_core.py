"""週の成績の us に、核の regime の紙の評価額を載せる道のテスト（#3648）。"""

import json
from datetime import date, datetime
from types import SimpleNamespace

import pandas as pd

from src.trading.paper_equity import compute_weekly_results
from src.trading.paper_weekly_regime import (
    CORE_SOURCE,
    CORE_SOURCE_KEY,
    build_regime_core_series,
    fill_us_core_weeks,
)


def _row(row_id, when, action, reason, shares, spy, fx, equity):
    return SimpleNamespace(
        id=row_id,
        executed_at=when,
        action=action,
        reason=reason,
        shares=shares,
        spy_price_usd=spy,
        usdjpy_rate=fx,
        equity_now_jpy=equity,
    )


def _rows():
    # 2026-10-12 の週（W42）に建て、W43（10-19〜10-23）を持ち、W44 の 10-28 に出る
    rows = [_row(1, datetime(2026, 10, 9, 21, 30), "entry", "regime_entry", 16, 700, 150, 1e6)]
    day = pd.bdate_range("2026-10-12", "2026-10-27")
    for i, d in enumerate(day, start=2):
        rows.append(
            _row(
                i,
                d.to_pydatetime().replace(hour=22, minute=30),
                "noop",
                "daily_noop",
                16,
                700 + i,
                150,
                1e6 + i * 1000,
            )
        )
    rows.append(
        _row(99, datetime(2026, 10, 28, 22, 30), "exit", "initial_stop", 0, 690, 150, 990000)
    )
    return rows


def _fetcher(ticker, start, end):
    return {"total_return": 0.01, "start": start}


def _closes(ticker, start, end):
    days = pd.bdate_range("2026-09-01", "2026-12-31")
    return pd.Series([100.0 + i for i in range(len(days))], index=days)


def _us(as_of, core):
    result = compute_weekly_results(
        pd.DataFrame(),
        lambda m, s: None,
        1_000_000.0,
        as_of,
        _fetcher,
        benchmark_close_loader=_closes,
        regime_core=core,
    )
    return result["markets"]["us"]


def test_held_week_has_exposure_and_drawdown():
    """核が持つ週の us の投資比率は 0 でなく、年率と最大の落ち込みは null でない"""
    us = _us(date(2026, 10, 24), build_regime_core_series(_rows()))
    assert us["exposure"] is not None and us["exposure"] > 0
    assert us["max_exposure"] >= us["exposure"]
    assert us["annualized_return"] is not None
    assert us["max_drawdown"] is not None
    # 10-16 の評価額 1,005,000 から 10-23 の 1,010,000
    assert abs(us["weekly_return"] - (1_010_000 / 1_005_000 - 1)) < 1e-5
    assert us[CORE_SOURCE_KEY] == CORE_SOURCE
    assert us["benchmark_ticker"] == "^GSPC"


def test_week_after_exit_has_zero_exposure():
    """出た後の週は投資比率が 0 で、評価額は動かない"""
    us = _us(date(2026, 11, 7), build_regime_core_series(_rows()))
    assert us["exposure"] == 0
    assert us["weekly_return"] == 0
    assert us["max_drawdown"] is not None


def test_week_with_exit_counts_fill():
    """週の中の建てと決済の行を約定として数える"""
    us = _us(date(2026, 10, 31), build_regime_core_series(_rows()))
    assert us["fills"] == 1


def test_without_core_keeps_old_row():
    """核の記録を渡さなければ、us は今までどおり 0 の行で、印は None"""
    us = _us(date(2026, 10, 24), None)
    assert us["exposure"] == 0
    assert us["max_drawdown"] is None
    assert us[CORE_SOURCE_KEY] is None


def test_fill_us_core_weeks_replaces_only_us(tmp_path):
    """印の無い週のファイルは us の行だけを核の値で埋め、jp と元手は残す"""
    old = {
        "week": "2026-W43",
        "start": "2026-10-19",
        "end": "2026-10-23",
        "initial_balance": 1_000_000.0,
        "markets": {"jp": {"exposure": 0.3}, "us": {"exposure": 0.0, "max_drawdown": None}},
    }
    (tmp_path / "2026-W43.json").write_text(json.dumps(old), encoding="utf-8")
    core = build_regime_core_series(_rows())
    fill_us_core_weeks(str(tmp_path), lambda day: {"markets": {"us": _us(day, core)}})
    data = json.loads((tmp_path / "2026-W43.json").read_text(encoding="utf-8"))
    assert data["markets"]["jp"] == {"exposure": 0.3}
    assert data["initial_balance"] == 1_000_000.0
    assert data["markets"]["us"]["exposure"] > 0
    assert data["markets"]["us"][CORE_SOURCE_KEY] == CORE_SOURCE


def test_fill_us_core_weeks_marks_week_before_core(tmp_path):
    """核の記録の前の週は us に印を null で足すだけにする"""
    old = {
        "week": "2026-W30",
        "start": "2026-07-20",
        "end": "2026-07-24",
        "markets": {"us": {"exposure": 0.0}},
    }
    (tmp_path / "2026-W30.json").write_text(json.dumps(old), encoding="utf-8")
    core = build_regime_core_series(_rows())
    fill_us_core_weeks(str(tmp_path), lambda day: {"markets": {"us": _us(day, core)}})
    data = json.loads((tmp_path / "2026-W30.json").read_text(encoding="utf-8"))
    assert data["markets"]["us"] == {"exposure": 0.0, CORE_SOURCE_KEY: None}


def test_build_series_empty():
    """行が無ければ None"""
    assert build_regime_core_series([]) is None
