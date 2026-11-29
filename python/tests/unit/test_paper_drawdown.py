"""紙の週の成績の最大の落ち込みと Calmar（#2209）。値は手で計算したものと比べる。"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.trading.brokers.base import OrderSide
from src.trading.paper_drawdown import (
    annualized_return,
    benchmark_closes,
    calmar,
    drawdown_fields,
    max_drawdown,
)
from src.trading.paper_equity import compute_weekly_results
from src.trading.paper_weekly_backfill import (
    _is_old_basis,
    _lacks_drawdown,
    backfill_previous_weeks,
    write_week_file_unless_worse,
)


def _series(values: list[float]) -> pd.Series:
    return pd.Series(values, index=pd.bdate_range("2026-10-01", periods=len(values)))


def test_max_drawdown_matches_hand_value() -> None:
    # 最高値 110 から 99 へ: 99 / 110 - 1 = -0.1
    assert max_drawdown(_series([100.0, 110.0, 99.0, 121.0])) == pytest.approx(0.1)


def test_calmar_matches_hand_value() -> None:
    # 21 日（日々の騰落 20）: 100 → 90（落ち込み 0.1）→ 最後に 110
    values = _series([100.0, 90.0] + [100.0] * 18 + [110.0])
    annual = 1.1 ** (252 / 20) - 1
    assert annualized_return(values) == pytest.approx(annual)
    assert max_drawdown(values) == pytest.approx(0.1)
    assert calmar(values) == pytest.approx(annual / 0.1)


def test_no_drawdown_gives_zero_and_null_calmar() -> None:
    values = _series([100.0 + i for i in range(21)])
    assert max_drawdown(values) == 0.0
    assert annualized_return(values) == pytest.approx(1.2 ** (252 / 20) - 1)
    assert calmar(values) is None


def test_single_day_gives_zero_drawdown_and_null_return() -> None:
    values = _series([100.0])
    assert max_drawdown(values) == 0.0
    assert annualized_return(values) is None
    assert calmar(values) is None


def test_short_period_calmar_is_null() -> None:
    # 日々の騰落が 19 では Calmar を書かない
    values = _series([100.0, 90.0] + [100.0] * 17 + [110.0])
    assert max_drawdown(values) == pytest.approx(0.1)
    assert calmar(values) is None


def test_drawdown_fields_null_without_series() -> None:
    fields = drawdown_fields(None, None)
    assert set(fields) == {
        "max_drawdown",
        "annualized_return",
        "calmar",
        "benchmark_max_drawdown",
        "benchmark_annualized_return",
        "benchmark_calmar",
    }
    assert all(value is None for value in fields.values())


def test_benchmark_closes_aligns_and_fills_holidays() -> None:
    index = pd.bdate_range("2026-10-05", "2026-10-09")
    raw = pd.Series(
        [10.0, 11.0, 12.0], index=pd.to_datetime(["2026-10-02", "2026-10-06", "2026-10-08"])
    )
    aligned = benchmark_closes(lambda t, s, e: raw, "1306.T", index)
    assert aligned is not None
    assert aligned.tolist() == [10.0, 11.0, 11.0, 12.0, 12.0]
    assert benchmark_closes(None, "1306.T", index) is None


def _prices(market: str, symbol: str) -> pd.Series:
    # 10/1 起点の終値。10/2 に 90 へ落ち、その後 100
    idx = pd.bdate_range("2026-09-21", "2026-10-31")
    values = [100.0 if day != pd.Timestamp("2026-10-02") else 90.0 for day in idx]
    return pd.Series(values, index=idx)


def test_compute_weekly_results_adds_fields_and_keeps_existing() -> None:
    orders = pd.DataFrame(
        [("jp", "7203", int(OrderSide.BUY), 1000, 100.0, "2026-10-01")],
        columns=["market", "symbol", "side", "qty", "fill_price", "filled_at"],
    )

    def fetcher(ticker: str, start: str, end: str) -> dict:
        return {"total_return": 0.01, "start": start}

    def bench(ticker: str, start: str, end: str) -> pd.Series:
        idx = pd.bdate_range("2026-09-21", "2026-10-31")
        return pd.Series(
            [50.0 if day == pd.Timestamp("2026-10-05") else 100.0 for day in idx], index=idx
        )

    without = compute_weekly_results(orders, _prices, 1_000_000.0, date(2026, 10, 10), fetcher)
    result = compute_weekly_results(
        orders, _prices, 1_000_000.0, date(2026, 10, 10), fetcher, benchmark_close_loader=bench
    )
    jp = result["markets"]["jp"]
    # 評価額: 100 万円が 10/2 に 99 万円へ（保有 10 万円が 9 万円）→ 落ち込み 0.01
    assert jp["max_drawdown"] == pytest.approx(0.01)
    assert jp["benchmark_max_drawdown"] == pytest.approx(0.5)
    # 10/1〜10/9 の 7 日は短いため Calmar は null
    assert jp["calmar"] is None and jp["benchmark_calmar"] is None
    # 今の欄は値も名前も変わらない
    for key in ("weekly_return", "benchmark_return", "excess_return", "exposure", "fills"):
        assert jp[key] == without["markets"]["jp"][key]
    assert without["markets"]["jp"]["benchmark_max_drawdown"] is None
    # 約定の無い市場は全部 null
    assert result["markets"]["us"]["max_drawdown"] is None
    json.dumps(result)


def test_backfill_recomputes_weeks_without_drawdown() -> None:
    old = {"markets": {"jp": {"excess_basis": "exposure_scaled", "excess_return": 0.0}}}
    # 落ち込みの欄の欠けは計算の印の古さとは別に見る（切り替えの前の週には当てない）
    assert not _is_old_basis(old)
    assert _lacks_drawdown(old)
    old["markets"]["jp"]["max_drawdown"] = None
    assert not _lacks_drawdown(old)


def _week_without_drawdown(week: str, start: str, end: str) -> dict[str, Any]:
    return {
        "week": week,
        "start": start,
        "end": end,
        "initial_balance": 1_000_000.0,
        "markets": {
            "jp": {"weekly_return": 0.01, "excess_return": 0.0, "excess_basis": "exposure_scaled"}
        },
    }


def test_backfill_fills_drawdown_only_after_switch(tmp_path: Path) -> None:
    before = _week_without_drawdown("2026-W45", "2026-11-02", "2026-11-06")
    after = _week_without_drawdown("2026-W47", "2026-11-16", "2026-11-20")
    (tmp_path / "2026-W45.json").write_text(json.dumps(before), encoding="utf-8")
    (tmp_path / "2026-W47.json").write_text(json.dumps(after), encoding="utf-8")
    filled = json.loads(json.dumps(after))
    filled["markets"]["jp"]["max_drawdown"] = 0.0
    compute_week = MagicMock(return_value=filled)
    backfill_previous_weeks(
        date(2026, 11, 27),
        compute_week,
        str(tmp_path),
        frozen_before=date(2026, 11, 16),
        base_balance=1_000_000.0,
    )
    # 切り替えの後の週だけを計算し直し、前の週は書き直さない
    compute_week.assert_called_once_with(date(2026, 11, 21))
    assert json.loads((tmp_path / "2026-W45.json").read_text(encoding="utf-8")) == before
    written = json.loads((tmp_path / "2026-W47.json").read_text(encoding="utf-8"))
    assert written["markets"]["jp"]["max_drawdown"] == 0.0


def test_rewrite_keeps_drawdown_when_close_loader_fails(tmp_path: Path) -> None:
    orders = pd.DataFrame(
        [("jp", "7203", int(OrderSide.BUY), 1000, 100.0, "2026-10-01")],
        columns=["market", "symbol", "side", "qty", "fill_price", "filled_at"],
    )

    def fetcher(ticker: str, start: str, end: str) -> dict:
        return {"total_return": 0.01, "start": start}

    def bench(ticker: str, start: str, end: str) -> pd.Series:
        idx = pd.bdate_range("2026-09-21", "2026-10-31")
        return pd.Series(
            [50.0 if day == pd.Timestamp("2026-10-05") else 100.0 for day in idx], index=idx
        )

    def failing(ticker: str, start: str, end: str) -> None:
        return None

    first = compute_weekly_results(
        orders, _prices, 1_000_000.0, date(2026, 10, 10), fetcher, benchmark_close_loader=bench
    )
    write_week_file_unless_worse(str(tmp_path), first)
    again = compute_weekly_results(
        orders, _prices, 1_000_000.0, date(2026, 10, 10), fetcher, benchmark_close_loader=failing
    )
    assert again["markets"]["jp"]["benchmark_max_drawdown"] is None
    _, kept = write_week_file_unless_worse(str(tmp_path), again)
    written = json.loads((tmp_path / f"{first['week']}.json").read_text(encoding="utf-8"))
    for data in (kept, written):
        # 取得の失敗の回の null で、取れていた落ち込みの欄を消さない
        assert data["markets"]["jp"]["benchmark_max_drawdown"] == pytest.approx(0.5)
        assert data["markets"]["jp"]["max_drawdown"] == pytest.approx(0.01)


def _week_with_null_benchmark(week: str, start: str, end: str) -> dict[str, Any]:
    data = _week_without_drawdown(week, start, end)
    data["markets"]["jp"].update(
        {
            "max_drawdown": 0.01,
            "annualized_return": None,
            "calmar": None,
            "benchmark_max_drawdown": None,
            "benchmark_annualized_return": None,
            "benchmark_calmar": None,
        }
    )
    return data


def test_backfill_recomputes_null_benchmark_drawdown_only_after_switch(tmp_path: Path) -> None:
    before = _week_with_null_benchmark("2026-W45", "2026-11-02", "2026-11-06")
    after = _week_with_null_benchmark("2026-W47", "2026-11-16", "2026-11-20")
    (tmp_path / "2026-W45.json").write_text(json.dumps(before), encoding="utf-8")
    (tmp_path / "2026-W47.json").write_text(json.dumps(after), encoding="utf-8")
    filled = json.loads(json.dumps(after))
    filled["markets"]["jp"]["benchmark_max_drawdown"] = 0.5
    compute_week = MagicMock(return_value=filled)
    backfill_previous_weeks(
        date(2026, 11, 27),
        compute_week,
        str(tmp_path),
        frozen_before=date(2026, 11, 16),
        base_balance=1_000_000.0,
    )
    # 切り替えの後の週だけを計算し直し、前の週は書き直さない
    compute_week.assert_called_once_with(date(2026, 11, 21))
    assert json.loads((tmp_path / "2026-W45.json").read_text(encoding="utf-8")) == before
    written = json.loads((tmp_path / "2026-W47.json").read_text(encoding="utf-8"))
    assert written["markets"]["jp"]["benchmark_max_drawdown"] == 0.5


def test_backfill_recomputes_null_benchmark_drawdown_outside_review_range(
    tmp_path: Path,
) -> None:
    week = _week_with_null_benchmark("2026-W43", "2026-10-19", "2026-10-23")
    (tmp_path / "2026-W43.json").write_text(json.dumps(week), encoding="utf-8")
    filled = json.loads(json.dumps(week))
    filled["markets"]["jp"]["benchmark_max_drawdown"] = 0.5
    filled["markets"]["jp"]["weekly_return"] = 0.99

    def compute(day: date) -> dict[str, Any]:
        # 見る範囲の中のファイルの無い週は、この試しでは計算が落ちたことにする
        if day != date(2026, 10, 24):
            raise RuntimeError("no data")
        return filled

    compute_week = MagicMock(side_effect=compute)
    backfill_previous_weeks(date(2026, 11, 27), compute_week, str(tmp_path))
    compute_week.assert_any_call(date(2026, 10, 24))
    written = json.loads((tmp_path / "2026-W43.json").read_text(encoding="utf-8"))
    # 落ち込みの欄だけを埋め、ほかの欄は今のファイルのまま
    assert written["markets"]["jp"]["benchmark_max_drawdown"] == 0.5
    assert written["markets"]["jp"]["weekly_return"] == 0.01


def test_backfill_skips_null_benchmark_of_market_without_equity(tmp_path: Path) -> None:
    # 評価額の無い市場（約定の無い市場）の null は取得の失敗ではないため計算し直さない
    week = _week_with_null_benchmark("2026-W43", "2026-10-19", "2026-10-23")
    week["markets"]["jp"]["max_drawdown"] = None
    (tmp_path / "2026-W43.json").write_text(json.dumps(week), encoding="utf-8")
    compute_week = MagicMock(return_value=week)
    backfill_previous_weeks(date(2026, 11, 27), compute_week, str(tmp_path))
    # 見る範囲の外の W43 は計算し直さない（範囲の中のファイルの無い週は計算する）
    assert date(2026, 10, 24) not in [c.args[0] for c in compute_week.call_args_list]
