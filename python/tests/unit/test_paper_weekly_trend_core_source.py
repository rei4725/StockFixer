"""紙の週の成績の流れの表で、us の core_source の印を列に出し累計を分けることのテスト（#3694・#3704）。"""

import math

from src.reporting.paper_weekly_trend import (
    CORE_SOURCE_COLUMN,
    CUM_EXCESS_COLUMN,
    CUM_WEEKLY_COLUMN,
    build_paper_weekly_trend,
    format_paper_weekly_markdown,
)


def _us(weekly, **extra):
    return {
        "benchmark_ticker": "SPY",
        "weekly_return": weekly,
        "benchmark_return": 0.0,
        "excess_return": weekly,
        "excess_basis": "exposure_scaled",
        "fills": 0,
        "partial_week": False,
        **extra,
    }


def _report(week, us):
    return {"week": week, "start": "2026-11-09", "end": "2026-11-13", "markets": {"us": us}}


def _mixed_reports():
    return [
        _report("2026-W45", _us(0.10)),
        _report("2026-W46", _us(0.10, core_source="regime_leverage_log")),
        _report("2026-W47", _us(0.10, core_source="regime_leverage_log")),
        _report("2026-W48", _us(0.10, core_source=None)),
        _report("2026-W49", _us(0.10)),
    ]


def test_core_source_column_per_week():
    df = build_paper_weekly_trend(_mixed_reports())
    assert CORE_SOURCE_COLUMN in df.columns
    values = list(df[CORE_SOURCE_COLUMN])
    assert values[1:3] == ["regime_leverage_log", "regime_leverage_log"]
    assert all(v is None or (isinstance(v, float) and math.isnan(v)) for v in values[::4])
    assert values[3] is None or (isinstance(values[3], float) and math.isnan(values[3]))


def test_core_source_column_follows_excess_basis():
    df = build_paper_weekly_trend(_mixed_reports())
    columns = list(df.columns)
    assert columns.index(CORE_SOURCE_COLUMN) == columns.index("excess_basis") + 1


def test_cum_weekly_return_does_not_cross_core_source():
    df = build_paper_weekly_trend(_mixed_reports())
    cum = list(df[CUM_WEEKLY_COLUMN])
    # 印の無い週（鍵なし・null）は1つの群、核の印の週は別の群で累計する
    assert math.isclose(cum[0], 0.10)
    assert math.isclose(cum[1], 0.10)
    assert math.isclose(cum[2], 0.21)
    assert math.isclose(cum[3], 0.21)
    assert math.isclose(cum[4], 0.331)


def test_cum_excess_return_does_not_cross_core_source():
    # 同じ excess_basis でも、核の印の週と印の無い週は別の群で累計する（#3704）
    df = build_paper_weekly_trend(_mixed_reports())
    cum = list(df[CUM_EXCESS_COLUMN])
    assert math.isclose(cum[0], 0.10)
    assert math.isclose(cum[1], 0.10)
    assert math.isclose(cum[2], 0.21)
    assert math.isclose(cum[3], 0.21)
    assert math.isclose(cum[4], 0.331)


def test_cum_excess_return_without_core_source_is_one_group():
    reports = [_report("2026-W45", _us(0.10)), _report("2026-W46", _us(0.10, core_source=None))]
    cum = list(build_paper_weekly_trend(reports)[CUM_EXCESS_COLUMN])
    assert math.isclose(cum[0], 0.10)
    assert math.isclose(cum[1], 0.21)


def test_markdown_core_source_cell():
    markdown = format_paper_weekly_markdown(build_paper_weekly_trend(_mixed_reports()))
    lines = markdown.splitlines()
    columns = [c.strip() for c in lines[0].strip("|").split("|")]
    first = [c.strip() for c in lines[2].strip("|").split("|")]
    second = [c.strip() for c in lines[3].strip("|").split("|")]
    assert first[columns.index(CORE_SOURCE_COLUMN)] == ""
    assert second[columns.index(CORE_SOURCE_COLUMN)] == "regime_leverage_log"
