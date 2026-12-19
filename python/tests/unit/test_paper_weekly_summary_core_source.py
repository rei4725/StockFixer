"""紙の週の成績の知らせの us の行に、核 regime の評価額の印を出すことのテスト（#3694）。"""

import copy

from src.reporting.paper_weekly_summary import format_paper_weekly_summary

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

_EXPECTED_US_FIRST = (
    "【us】週 +1.23%｜ベンチマーク SPY +1.00%｜超過 +0.45%｜投資比率 78.00%｜約定 0件"
)


def _with_us(**extra):
    week = copy.deepcopy(_WEEK)
    week["markets"]["us"].update(extra)
    return week


def _us_first_line(text):
    return next(line for line in text.splitlines() if line.startswith("【us】"))


def test_core_source_week_marks_us_line():
    text = format_paper_weekly_summary(_with_us(core_source="regime_leverage_log"))
    line = _us_first_line(text)
    assert line.startswith(_EXPECTED_US_FIRST)
    assert line != _EXPECTED_US_FIRST
    assert "核 regime の評価額" in line


def test_week_without_key_text_unchanged():
    assert _us_first_line(format_paper_weekly_summary(_WEEK)) == _EXPECTED_US_FIRST


def test_null_core_source_text_identical_to_missing_key():
    without = format_paper_weekly_summary(_WEEK)
    null = format_paper_weekly_summary(_with_us(core_source=None))
    assert null == without
    assert "核 regime" not in null


def test_mark_only_on_us_line():
    text = format_paper_weekly_summary(_with_us(core_source="regime_leverage_log"))
    marked = [line for line in text.splitlines() if "核 regime" in line]
    assert len(marked) == 1
    assert marked[0].startswith("【us】")
