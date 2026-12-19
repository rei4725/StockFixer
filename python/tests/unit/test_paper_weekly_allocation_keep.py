"""週の成績の書き直しと見直しで、cores.allocation の落ち込みの欄と cores の鍵を残すテスト（#3679）。"""

from __future__ import annotations

import copy
import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Optional

from src.trading.paper_weekly_backfill import (
    _fill_week_benchmark_drawdown,
    _null_benchmark_drawdown,
    write_week_file_unless_worse,
)

_WEEK = "2026-W50"
_WEEK_END = date(2026, 12, 11)


def _row(mdd: Optional[float] = -0.1, bench_mdd: Optional[float] = -0.05) -> dict[str, Any]:
    return {
        "excess_return": 0.01,
        "max_drawdown": mdd,
        "annualized_return": None if mdd is None else 0.2,
        "calmar": None if mdd is None else 2.0,
        "benchmark_max_drawdown": bench_mdd,
        "benchmark_annualized_return": None if bench_mdd is None else 0.1,
        "benchmark_calmar": None if bench_mdd is None else 2.0,
    }


def _alloc(mdd: Optional[float] = -0.2, bench_mdd: Optional[float] = -0.05) -> dict[str, Any]:
    row = _row(mdd, bench_mdd)
    del row["excess_return"]
    row.update({"source": "allocation_rebalance_log", "weekly_return": 0.03, "fills": 1})
    return row


def _week(alloc: Any = None, cores: bool = True) -> dict[str, Any]:
    data: dict[str, Any] = {"week": _WEEK, "end": "2026-12-11", "markets": {"us": _row()}}
    if cores:
        data["cores"] = {"allocation": alloc}
    return data


def _write(tmp_path: Path, data: dict[str, Any]) -> None:
    (tmp_path / f"{_WEEK}.json").write_text(json.dumps(data), encoding="utf-8")


def _read(tmp_path: Path) -> dict[str, Any]:
    return json.loads((tmp_path / f"{_WEEK}.json").read_text(encoding="utf-8"))


def test_rewrite_keeps_allocation_benchmark_drawdown(tmp_path: Path) -> None:
    """新しい結果の allocation の benchmark_ の3つが null でも、今の値を残す"""
    _write(tmp_path, _week(_alloc()))
    new = _week(_alloc(bench_mdd=None))
    new["cores"]["allocation"]["weekly_return"] = 0.04
    write_week_file_unless_worse(str(tmp_path), new)
    alloc = _read(tmp_path)["cores"]["allocation"]
    assert alloc["benchmark_max_drawdown"] == -0.05
    assert alloc["benchmark_annualized_return"] == 0.1
    assert alloc["benchmark_calmar"] == 2.0
    assert alloc["weekly_return"] == 0.04


def test_rewrite_keeps_allocation_account_drawdown(tmp_path: Path) -> None:
    """新しい結果の allocation の評価額の側の3つが null でも、今の値を残す"""
    _write(tmp_path, _week(_alloc()))
    write_week_file_unless_worse(str(tmp_path), _week(_alloc(mdd=None)))
    alloc = _read(tmp_path)["cores"]["allocation"]
    assert alloc["max_drawdown"] == -0.2
    assert alloc["annualized_return"] == 0.2
    assert alloc["calmar"] == 2.0
    assert alloc["benchmark_max_drawdown"] == -0.05


def test_rewrite_without_cores_keeps_current_cores(tmp_path: Path) -> None:
    """新しい結果に cores の鍵が無い週を書き直すと、今のファイルの cores がそのまま残る"""
    current = _week(_alloc())
    _write(tmp_path, current)
    _, kept = write_week_file_unless_worse(str(tmp_path), _week(cores=False))
    assert _read(tmp_path)["cores"] == current["cores"]
    assert kept["cores"] == current["cores"]


def test_rewrite_without_current_cores_writes_new_cores(tmp_path: Path) -> None:
    """今のファイルに cores が無ければ、新しい結果の cores をそのまま書く"""
    _write(tmp_path, _week(cores=False))
    write_week_file_unless_worse(str(tmp_path), _week(_alloc(bench_mdd=None)))
    assert _read(tmp_path)["cores"]["allocation"]["benchmark_max_drawdown"] is None


def test_null_benchmark_drawdown_sees_allocation() -> None:
    """markets に null が無くても、allocation のベンチマークの落ち込みが null なら True"""
    assert _null_benchmark_drawdown(_week(_alloc(bench_mdd=None)))
    assert not _null_benchmark_drawdown(_week(_alloc()))
    assert not _null_benchmark_drawdown(_week(None))
    assert not _null_benchmark_drawdown(_week(cores=False))


def test_fill_allocation_benchmark_drawdown_only(tmp_path: Path) -> None:
    """allocation の benchmark_max_drawdown だけが null の週を埋め、ほかの欄は変えない"""
    current = _week(_alloc(bench_mdd=None))
    _write(tmp_path, current)
    result = _week(_alloc(mdd=-0.9, bench_mdd=-0.07))
    result["markets"]["us"] = _row(mdd=-0.8, bench_mdd=-0.6)
    result["cores"]["allocation"]["weekly_return"] = 0.5
    days: list[date] = []

    def _compute(as_of: date) -> dict[str, Any]:
        days.append(as_of)
        return copy.deepcopy(result)

    _fill_week_benchmark_drawdown(_WEEK, _WEEK_END, _compute, str(tmp_path))
    after = _read(tmp_path)
    assert days == [_WEEK_END + timedelta(days=1)]
    assert after["markets"] == current["markets"]
    alloc = after["cores"]["allocation"]
    expected = dict(current["cores"]["allocation"])
    expected.update(
        benchmark_max_drawdown=-0.07, benchmark_annualized_return=0.1, benchmark_calmar=2.0
    )
    assert alloc == expected


def test_fill_allocation_stays_when_recomputed_null(tmp_path: Path) -> None:
    """計算し直しても allocation のベンチマークの落ち込みが null なら書かない"""
    current = _week(_alloc(bench_mdd=None))
    _write(tmp_path, current)
    before = (tmp_path / f"{_WEEK}.json").read_text(encoding="utf-8")
    _fill_week_benchmark_drawdown(
        _WEEK, _WEEK_END, lambda _: _week(_alloc(bench_mdd=None)), str(tmp_path)
    )
    assert (tmp_path / f"{_WEEK}.json").read_text(encoding="utf-8") == before
