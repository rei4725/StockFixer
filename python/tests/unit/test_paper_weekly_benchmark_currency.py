"""紙の週の us の行の比べる指数の通貨 benchmark_currency を、週の流れの表と Discord の文に出すことのテスト（#3749）。"""

import copy
import math

from src.reporting.paper_weekly_summary import format_paper_weekly_summary
from src.reporting.paper_weekly_trend import (
    BENCHMARK_CURRENCY_COLUMN,
    CORE_SOURCE_COLUMN,
    CUM_EXCESS_COLUMN,
    CUM_WEEKLY_COLUMN,
    build_paper_weekly_trend,
    format_paper_weekly_markdown,
)

_CORE = "regime_leverage_log"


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


def _reports():
    return [
        _report("2026-W45", _us(0.10)),
        _report("2026-W46", _us(0.10, core_source=_CORE, benchmark_currency="JPY")),
        _report("2026-W47", _us(0.10, core_source=_CORE, benchmark_currency="USD")),
        _report("2026-W48", _us(0.10, core_source=_CORE, benchmark_currency=None)),
    ]


def _empty(value):
    return value is None or (isinstance(value, float) and math.isnan(value))


def test_benchmark_currency_column_follows_core_source():
    columns = list(build_paper_weekly_trend(_reports()).columns)
    assert columns.index(BENCHMARK_CURRENCY_COLUMN) == columns.index(CORE_SOURCE_COLUMN) + 1


def test_benchmark_currency_column_values():
    values = list(build_paper_weekly_trend(_reports())[BENCHMARK_CURRENCY_COLUMN])
    assert _empty(values[0])
    assert values[1:3] == ["JPY", "USD"]
    assert _empty(values[3])


def test_benchmark_currency_does_not_split_cumulative():
    # 累計の分け方は変えない（通貨の違う核の週も1つの群のまま）
    df = build_paper_weekly_trend(_reports())
    assert math.isclose(df[CUM_WEEKLY_COLUMN][3], 0.331)
    assert math.isclose(df[CUM_EXCESS_COLUMN][3], 0.331)


def test_markdown_benchmark_currency_cell():
    lines = format_paper_weekly_markdown(build_paper_weekly_trend(_reports())).splitlines()
    columns = [c.strip() for c in lines[0].strip("|").split("|")]
    cells = [[c.strip() for c in line.strip("|").split("|")] for line in lines[2:]]
    index = columns.index(BENCHMARK_CURRENCY_COLUMN)
    assert [row[index] for row in cells] == ["", "JPY", "USD", ""]


_WEEK = {
    "week": "2026-W50",
    "start": "2026-12-07",
    "end": "2026-12-11",
    "markets": {
        "jp": {
            "weekly_return": 0.001,
            "benchmark_ticker": "1306.T",
            "benchmark_return": 0.002,
            "excess_return": -0.001,
            "exposure": 0.1,
            "fills": 2,
            "partial_week": False,
        },
        "us": {
            "weekly_return": 0.0123,
            "benchmark_ticker": "SPY",
            "benchmark_return": 0.01,
            "excess_return": 0.0045,
            "exposure": 0.78,
            "fills": 0,
            "partial_week": False,
        },
    },
}
_US_FIRST = "【us】週 +1.23%｜ベンチマーク SPY +1.00%｜超過 +0.45%｜投資比率 78.00%｜約定 0件"
_CORE_MARK = "｜核 regime の評価額"


def _with_us(**extra):
    week = copy.deepcopy(_WEEK)
    week["markets"]["us"].update(extra)
    return week


def _us_first_line(text):
    return next(line for line in text.splitlines() if line.startswith("【us】"))


def test_summary_jpy_core_week_marks_yen():
    text = format_paper_weekly_summary(_with_us(core_source=_CORE, benchmark_currency="JPY"))
    assert _us_first_line(text) == _US_FIRST + _CORE_MARK + "｜指数は円で比べた"


def test_summary_usd_core_week_marks_dollar():
    text = format_paper_weekly_summary(_with_us(core_source=_CORE, benchmark_currency="USD"))
    assert _us_first_line(text) == _US_FIRST + _CORE_MARK + "｜指数はドルのまま比べた"


def test_summary_core_week_without_currency_unchanged():
    expected = _US_FIRST + _CORE_MARK
    no_key = format_paper_weekly_summary(_with_us(core_source=_CORE))
    null = format_paper_weekly_summary(_with_us(core_source=_CORE, benchmark_currency=None))
    assert _us_first_line(no_key) == expected
    assert null == no_key


def test_summary_currency_without_core_mark_unchanged():
    without = format_paper_weekly_summary(_WEEK)
    for currency in ("JPY", "USD"):
        assert format_paper_weekly_summary(_with_us(benchmark_currency=currency)) == without


def test_summary_currency_mark_only_on_us_line():
    text = format_paper_weekly_summary(_with_us(core_source=_CORE, benchmark_currency="JPY"))
    marked = [line for line in text.splitlines() if "円で比べた" in line]
    assert len(marked) == 1
    assert marked[0].startswith("【us】")
