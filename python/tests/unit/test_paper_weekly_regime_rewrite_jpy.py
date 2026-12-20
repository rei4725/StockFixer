"""ドルの指数で比べて書いた核の us の週を、円の比べに書き直す道のテスト（#3730）。"""

import json
from datetime import date, datetime

import pandas as pd
import pytest
from tests.unit.test_paper_weekly_regime_core import _closes, _fetcher, _row

import src.trading.paper_equity as paper_equity
from src.trading.paper_equity import compute_weekly_results
from src.trading.paper_weekly_regime import (
    BENCHMARK_CURRENCY_KEY,
    CORE_SOURCE,
    CORE_SOURCE_KEY,
    JPY,
    USD,
    build_regime_core_series,
    rewrite_us_core_weeks_in_jpy,
)

_REAL_COMPUTE = compute_weekly_results


def _rows(with_fx=True):
    """10-09 に建て、10-12〜10-27 を持つ核の記録。ドル円は日ごとに 0.5 円ずつ上がる。"""
    fx0 = 150.0 if with_fx else None
    rows = [_row(1, datetime(2026, 10, 9, 21, 30), "entry", "regime_entry", 16, 700, fx0, 1e6)]
    for i, d in enumerate(pd.bdate_range("2026-10-12", "2026-10-27"), start=2):
        fx = 150 + i * 0.5 if with_fx else None
        when = d.to_pydatetime().replace(hour=22, minute=30)
        rows.append(_row(i, when, "noop", "daily_noop", 16, 700 + i, fx, 1e6 + i * 1000))
    return rows


def _compute(core):
    calls = []

    def compute(day):
        calls.append(day)
        return compute_weekly_results(
            pd.DataFrame(),
            lambda m, s: None,
            1_000_000.0,
            day,
            _fetcher,
            benchmark_close_loader=_closes,
            regime_core=core,
        )

    compute.calls = calls
    return compute


def _old_us(**extra):
    """直す前にドルの指数と比べて書いた核の us の行。"""
    return {
        "weekly_return": 0.004975,
        "benchmark_ticker": "^GSPC",
        "benchmark_return": 0.01,
        "excess_return": -0.123,
        "benchmark_max_drawdown": -0.456,
        "exposure": 0.17,
        CORE_SOURCE_KEY: CORE_SOURCE,
        **extra,
    }


def _week_file(tmp_path, name, end, us, **extra):
    data = {
        "week": name,
        "start": (date.fromisoformat(end) - pd.Timedelta(days=4)).isoformat(),
        "end": end,
        "initial_balance": 1_000_000.0,
        "markets": {"jp": {"exposure": 0.3, "excess_return": 0.01}, "us": us},
        **extra,
    }
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_core_week_without_currency_is_rewritten_in_jpy(tmp_path):
    """印があり benchmark_currency の無い核の週は、円の比べに書き直され JPY になる"""
    allocation = {"allocation": {"weekly_return": 0.02}}
    path = _week_file(tmp_path, "2026-W43", "2026-10-23", _old_us(), cores=allocation)
    core = build_regime_core_series(_rows())
    compute = _compute(core)
    rewrite_us_core_weeks_in_jpy(str(tmp_path), compute)
    data = _read(path)
    us = data["markets"]["us"]
    assert us[BENCHMARK_CURRENCY_KEY] == JPY
    # 10-16 のドル円 153.0（i=6）から 10-23 の 155.5（i=11）
    expected = (1 + 0.01) * (155.5 / 153.0) - 1
    assert us["benchmark_return"] == pytest.approx(expected)
    assert us["excess_return"] == pytest.approx(
        us["weekly_return"] - us["exposure"] * expected, abs=1e-6
    )
    assert us["excess_return"] != -0.123
    assert us["benchmark_max_drawdown"] != -0.456
    assert us == compute(date(2026, 10, 24))["markets"]["us"]
    # jp・元手・cores.allocation の行は変わらない
    assert data["markets"]["jp"] == {"exposure": 0.3, "excess_return": 0.01}
    assert data["initial_balance"] == 1_000_000.0
    assert data["cores"] == allocation


def test_week_without_fx_gets_usd_mark(tmp_path):
    """ドル円の無い核の記録では書き直せず、今の行に USD の印だけを足す"""
    path = _week_file(tmp_path, "2026-W43", "2026-10-23", _old_us())
    core = build_regime_core_series(_rows(with_fx=False))
    rewrite_us_core_weeks_in_jpy(str(tmp_path), _compute(core))
    data = _read(path)
    assert data["markets"]["us"] == _old_us(**{BENCHMARK_CURRENCY_KEY: USD})
    assert data["markets"]["jp"] == {"exposure": 0.3, "excess_return": 0.01}


@pytest.mark.parametrize(
    "us",
    [
        _old_us(**{BENCHMARK_CURRENCY_KEY: USD}),
        _old_us(**{BENCHMARK_CURRENCY_KEY: JPY}),
        # 約定の週（印は null）
        {
            "exposure": 0.4,
            "excess_return": 0.02,
            CORE_SOURCE_KEY: None,
            BENCHMARK_CURRENCY_KEY: USD,
        },
        {"exposure": 0.4, "excess_return": 0.02, CORE_SOURCE_KEY: None},
        # 印の無い週は fill_us_core_weeks の持ち場
        {"exposure": 0.0},
    ],
)
def test_other_weeks_are_unchanged(tmp_path, us):
    """benchmark_currency のある週・約定の週・印の無い週は変わらず、compute_week を呼ばない"""
    path = _week_file(tmp_path, "2026-W43", "2026-10-23", us)
    before = path.read_text(encoding="utf-8")
    compute = _compute(build_regime_core_series(_rows()))
    rewrite_us_core_weeks_in_jpy(str(tmp_path), compute)
    assert path.read_text(encoding="utf-8") == before
    assert compute.calls == []


def test_missing_dir_and_broken_file(tmp_path):
    """無いフォルダでは何もせず、壊れた週は飛ばして後の週を書き直す"""
    rewrite_us_core_weeks_in_jpy(str(tmp_path / "none"), _compute(None))
    assert not (tmp_path / "none").exists()
    (tmp_path / "2026-W42.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "notes.json").write_text("{}", encoding="utf-8")
    path = _week_file(tmp_path, "2026-W43", "2026-10-23", _old_us())
    rewrite_us_core_weeks_in_jpy(str(tmp_path), _compute(build_regime_core_series(_rows())))
    assert _read(path)["markets"]["us"][BENCHMARK_CURRENCY_KEY] == JPY
    assert (tmp_path / "2026-W42.json").read_text(encoding="utf-8") == "{not json"


def test_write_paper_weekly_results_rewrites_old_core_week(monkeypatch, tmp_path):
    """週の成績を書く回に、見直しの外の古い核の週も円の比べに書き直す"""
    core = build_regime_core_series(_rows())
    path = _week_file(tmp_path, "2026-W43", "2026-10-23", _old_us())

    def fake_compute(orders, price_loader, balance, day, fetcher, **kwargs):
        return _REAL_COMPUTE(
            pd.DataFrame(),
            lambda m, s: None,
            balance,
            day,
            _fetcher,
            benchmark_close_loader=_closes,
            regime_core=kwargs.get("regime_core"),
        )

    orders = pd.DataFrame([{"market": "jp", "symbol": "7203"}])
    monkeypatch.setattr(paper_equity, "_load_filled_orders", lambda: orders)
    monkeypatch.setattr(paper_equity, "load_cash_events", lambda raise_on_error: [])
    monkeypatch.setattr(paper_equity, "compute_weekly_results", fake_compute)
    monkeypatch.setattr(paper_equity, "load_regime_core", lambda: core)
    paper_equity.write_paper_weekly_results(date(2026, 12, 19), _fetcher, str(tmp_path))
    assert _read(path)["markets"]["us"][BENCHMARK_CURRENCY_KEY] == JPY
