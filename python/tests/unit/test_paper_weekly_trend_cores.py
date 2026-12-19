"""紙の週の成績の流れの表に、核の allocation の行を選びで足すことのテスト（#3681）。"""

import json

import pandas as pd
import pytest

from src.reporting.paper_weekly_trend import (
    CUM_WEEKLY_COLUMN,
    DRAWDOWN_METRICS,
    build_paper_weekly_trend,
    load_paper_weekly_reports,
    load_paper_weekly_trend,
)


def _market(weekly):
    return {
        "benchmark_ticker": "^N225",
        "weekly_return": weekly,
        "benchmark_return": 0.0,
        "excess_return": weekly,
        "excess_return_unscaled": weekly,
        "exposure": 0.5,
        "max_exposure": 0.6,
        "excess_basis": "exposure_scaled",
        "fills": 2,
        "partial_week": False,
    }


def _allocation(weekly, drawdown):
    return {
        "source": "allocation_rebalance_log",
        "initial_capital": 10000.0,
        "weekly_return": weekly,
        "exposure": 0.9,
        "max_exposure": 0.95,
        "fills": 1,
        "benchmark_ticker": "^GSPC",
        "max_drawdown": drawdown,
        "annualized_return": 0.3,
        "calmar": 2.0,
        "benchmark_max_drawdown": -0.05,
        "benchmark_annualized_return": 0.1,
        "benchmark_calmar": 1.5,
    }


def _write(directory, week, **extra):
    report = {
        "week": week,
        "start": "2026-11-09",
        "end": "2026-11-13",
        "markets": {"jp": _market(0.01)},
        **extra,
    }
    (directory / f"{week}.json").write_text(json.dumps(report), encoding="utf-8")


def _write_weeks(directory):
    """allocation のある週2つ、null の週、鍵の無い週、cores の無い週を書く。"""
    _write(directory, "2026-W44")
    _write(directory, "2026-W45", cores={})
    _write(directory, "2026-W46", cores={"allocation": None})
    _write(directory, "2026-W47", cores={"allocation": _allocation(0.02, -0.03)})
    _write(directory, "2026-W48", cores={"allocation": _allocation(-0.01, -0.04)})


def test_include_cores_adds_allocation_rows_with_own_cumulative(tmp_path):
    _write_weeks(tmp_path)
    df = build_paper_weekly_trend(load_paper_weekly_reports(str(tmp_path)), include_cores=True)

    alloc = df[df["market"] == "allocation"].reset_index(drop=True)
    # null の週（W46）と鍵の無い週（W44・W45）には行が無い
    assert list(alloc["week"]) == ["2026-W47", "2026-W48"]
    assert list(alloc["weekly_return"]) == pytest.approx([0.02, -0.01])
    assert list(alloc["exposure"]) == pytest.approx([0.9, 0.9])
    assert list(alloc["max_exposure"]) == pytest.approx([0.95, 0.95])
    assert list(alloc["fills"]) == pytest.approx([1.0, 1.0])
    assert list(alloc["benchmark_ticker"]) == ["^GSPC", "^GSPC"]
    assert list(alloc["max_drawdown"]) == pytest.approx([-0.03, -0.04])
    for metric in DRAWDOWN_METRICS:
        assert alloc[metric].notna().all(), metric
    # 累計は allocation の行だけの複利（jp の行と混ぜない）
    assert list(alloc[CUM_WEEKLY_COLUMN]) == pytest.approx([0.02, 1.02 * 0.99 - 1.0])
    jp = df[df["market"] == "jp"]
    assert list(jp[CUM_WEEKLY_COLUMN]) == pytest.approx([1.01**n - 1.0 for n in range(1, 6)])
    # 列は足さない
    assert list(df.columns) == list(load_paper_weekly_trend(str(tmp_path)).columns)


def test_default_ignores_cores_and_matches_table_without_cores(tmp_path):
    with_cores = tmp_path / "with"
    without = tmp_path / "without"
    with_cores.mkdir()
    without.mkdir()
    _write_weeks(with_cores)
    for week in ["2026-W44", "2026-W45", "2026-W46", "2026-W47", "2026-W48"]:
        _write(without, week)

    df = load_paper_weekly_trend(str(with_cores))

    assert "allocation" not in set(df["market"])
    pd.testing.assert_frame_equal(df, load_paper_weekly_trend(str(without)))
    pd.testing.assert_frame_equal(
        df, build_paper_weekly_trend(load_paper_weekly_reports(str(with_cores)), False)
    )


def test_include_cores_without_any_allocation_matches_default(tmp_path):
    _write(tmp_path, "2026-W44")
    _write(tmp_path, "2026-W45", cores={"allocation": None})
    reports = load_paper_weekly_reports(str(tmp_path))

    pd.testing.assert_frame_equal(
        build_paper_weekly_trend(reports, include_cores=True), build_paper_weekly_trend(reports)
    )


def test_load_passes_include_cores(tmp_path):
    _write_weeks(tmp_path)

    df = load_paper_weekly_trend(str(tmp_path), include_cores=True)

    assert list(df.loc[df["market"] == "allocation", "week"]) == ["2026-W47", "2026-W48"]
