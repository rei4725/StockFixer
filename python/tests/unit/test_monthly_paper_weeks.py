"""月次レポートの「紙の売買の週の成績」の節のテスト（#2577）"""

from __future__ import annotations

import json
from unittest.mock import patch

import pandas as pd

from src.infrastructure.in_memory import InMemoryAnalyticsQuery
from src.reporting.kpi import MonthlyKPI
from src.reporting.monthly import run_monthly_report, save_monthly_report_to_file
from src.reporting.monthly_paper_weeks import paper_weeks_lines
from src.reporting.monthly_report_trend import parse_monthly_market_rows, parse_monthly_report

_SECTION = "## 紙の売買の週の成績"
_HEADER = (
    "| 週 | 市場 | 開始 | 終了 | 騰落率 | ベンチマーク | 超過 | 投資比率 | 最大投資比率 | 約定数 |"
)
_NO_DATA = "紙の週の成績データなし"
_DIFF_SUMMARY = {
    "tracked_count": 0,
    "comparable_count": 0,
    "avg_abs_price_diff": 0.0,
    "avg_abs_diff_ratio": 0.0,
    "avg_paper_slippage": 0.0,
    "avg_real_slippage": 0.0,
}


def _section(weekly: float | None, bench: float, excess: float, exposure: float, fills: int):
    return {
        "weekly_return": weekly,
        "benchmark_ticker": "^N225",
        "benchmark_return": bench,
        "excess_return": excess,
        "exposure": exposure,
        "fills": fills,
    }


def _write_week(paper_dir, week: str, start: str, end: str, markets: dict) -> None:
    paper_dir.mkdir(parents=True, exist_ok=True)
    report = {"week": week, "start": start, "end": end, "markets": markets}
    (paper_dir / f"{week}.json").write_text(json.dumps(report), encoding="utf-8")


def _three_months(paper_dir) -> None:
    """10月末の週・11月の2週・12月頭の週。11月の週は jp と us を持つ。"""
    _write_week(
        paper_dir,
        "2026-W44",
        "2026-10-26",
        "2026-10-30",
        {"jp": _section(0.01, 0.02, -0.01, 0.5, 3)},
    )
    _write_week(
        paper_dir,
        "2026-W45",
        "2026-11-02",
        "2026-11-06",
        {
            "us": _section(0.002, 0.01, -0.001, 0.3, 0),
            "jp": _section(-0.000729, 0.0394, -0.0016, 0.25, 2),
        },
    )
    _write_week(
        paper_dir,
        "2026-W48",
        "2026-11-23",
        "2026-11-27",
        {"jp": _section(None, 0.005, 0.001, 0.4, 1)},
    )
    _write_week(
        paper_dir,
        "2026-W49",
        "2026-11-30",
        "2026-12-04",
        {"jp": _section(0.03, 0.01, 0.02, 0.6, 5)},
    )


def _table_rows(lines: list[str]) -> list[str]:
    return [line for line in lines if line.startswith("| 2026-W")]


def test_only_weeks_ending_in_target_month(tmp_path):
    paper_dir = tmp_path / "paper"
    _three_months(paper_dir)

    rows = _table_rows(paper_weeks_lines(str(paper_dir), "2026-11"))

    weeks = [row.split("|")[1].strip() for row in rows]
    # 10月に end のある W44 と、11-30 に始まり 12-04 に end のある W49 は載らない
    assert weeks == ["2026-W45", "2026-W45", "2026-W48"]


def test_one_row_per_week_and_market_matches_json(tmp_path):
    paper_dir = tmp_path / "paper"
    _three_months(paper_dir)

    lines = paper_weeks_lines(str(paper_dir), "2026-11")

    assert lines[0] == _SECTION
    assert _HEADER in lines
    assert _table_rows(lines) == [
        "| 2026-W45 | jp | 2026-11-02 | 2026-11-06 | -0.07% | 3.94% | -0.16% | 25.00% | N/A | 2 |",
        "| 2026-W45 | us | 2026-11-02 | 2026-11-06 | 0.20% | 1.00% | -0.10% | 30.00% | N/A | 0 |",
        # 値の無い週の騰落率は N/A
        "| 2026-W48 | jp | 2026-11-23 | 2026-11-27 | N/A | 0.50% | 0.10% | 40.00% | N/A | 1 |",
    ]
    assert lines[-1] == ""


def test_no_paper_dir_shows_no_data(tmp_path):
    lines = paper_weeks_lines(str(tmp_path / "paper"), "2026-11")

    assert lines == [_SECTION, "", _NO_DATA, ""]


def test_no_week_in_target_month_shows_no_data(tmp_path):
    paper_dir = tmp_path / "paper"
    _three_months(paper_dir)

    lines = paper_weeks_lines(str(paper_dir), "2026-09")

    assert lines == [_SECTION, "", _NO_DATA, ""]


def _write_raw_week(paper_dir, week: str, report: dict) -> None:
    """start・end の鍵を欠けさせられるよう、渡した dict をそのまま書く。"""
    paper_dir.mkdir(parents=True, exist_ok=True)
    (paper_dir / f"{week}.json").write_text(json.dumps(report), encoding="utf-8")


def test_missing_start_shows_na(tmp_path):
    paper_dir = tmp_path / "paper"
    _write_raw_week(
        paper_dir,
        "2026-W46",
        {
            "week": "2026-W46",
            "end": "2026-11-13",
            "markets": {"jp": _section(0.01, 0.02, -0.01, 0.5, 3)},
        },
    )

    rows = _table_rows(paper_weeks_lines(str(paper_dir), "2026-11"))

    # start の鍵が無い週の開始の欄は N/A（None や nan を書かない）
    assert rows == [
        "| 2026-W46 | jp | N/A | 2026-11-13 | 1.00% | 2.00% | -1.00% | 50.00% | N/A | 3 |"
    ]


def test_missing_or_null_fills_shows_na(tmp_path):
    paper_dir = tmp_path / "paper"
    no_fills = _section(0.01, 0.02, -0.01, 0.5, 0)
    del no_fills["fills"]
    null_fills = _section(0.002, 0.01, -0.001, 0.3, 0)
    null_fills["fills"] = None
    _write_week(
        paper_dir,
        "2026-W46",
        "2026-11-09",
        "2026-11-13",
        {"jp": no_fills, "us": null_fills},
    )

    rows = _table_rows(paper_weeks_lines(str(paper_dir), "2026-11"))

    # 市場の節に fills が無い・null の週の約定数の欄は N/A
    assert rows == [
        "| 2026-W46 | jp | 2026-11-09 | 2026-11-13 | 1.00% | 2.00% | -1.00% | 50.00% | N/A | N/A |",
        "| 2026-W46 | us | 2026-11-09 | 2026-11-13 | 0.20% | 1.00% | -0.10% | 30.00% | N/A | N/A |",
    ]


def test_max_exposure_column_value_missing_and_null(tmp_path):
    paper_dir = tmp_path / "paper"
    with_max = _section(0.01, 0.02, -0.01, 0.15, 3)
    with_max["max_exposure"] = 0.2345
    null_max = _section(0.002, 0.01, -0.001, 0.3, 0)
    null_max["max_exposure"] = None
    _write_week(
        paper_dir,
        "2026-W46",
        "2026-11-09",
        "2026-11-13",
        {"jp": with_max, "us": null_max},
    )
    # 鍵の無い古い週
    _write_week(
        paper_dir,
        "2026-W47",
        "2026-11-16",
        "2026-11-20",
        {"jp": _section(0.01, 0.02, -0.01, 0.5, 3)},
    )

    rows = _table_rows(paper_weeks_lines(str(paper_dir), "2026-11"))

    # 投資比率の次の列が最大投資比率。値のある週はその値、null と鍵の無い週は N/A
    assert rows == [
        "| 2026-W46 | jp | 2026-11-09 | 2026-11-13 | 1.00% | 2.00% | -1.00% "
        "| 15.00% | 23.45% | 3 |",
        "| 2026-W46 | us | 2026-11-09 | 2026-11-13 | 0.20% | 1.00% | -0.10% | 30.00% | N/A | 0 |",
        "| 2026-W47 | jp | 2026-11-16 | 2026-11-20 | 1.00% | 2.00% | -1.00% | 50.00% | N/A | 3 |",
    ]


def test_missing_end_week_is_excluded(tmp_path):
    paper_dir = tmp_path / "paper"
    _write_raw_week(
        paper_dir,
        "2026-W46",
        {
            "week": "2026-W46",
            "start": "2026-11-09",
            "markets": {"jp": _section(0.01, 0.02, -0.01, 0.5, 3)},
        },
    )

    # end の欠けた週しか無ければ、どの月にも行は出ず「データなし」
    for month in ("2026-11", "2026-10", "2026-12"):
        assert paper_weeks_lines(str(paper_dir), month) == [_SECTION, "", _NO_DATA, ""]


def test_missing_end_week_does_not_hide_other_weeks(tmp_path):
    paper_dir = tmp_path / "paper"
    _three_months(paper_dir)
    _write_raw_week(
        paper_dir,
        "2026-W46",
        {
            "week": "2026-W46",
            "start": "2026-11-09",
            "markets": {"jp": _section(0.01, 0.02, -0.01, 0.5, 3)},
        },
    )

    rows = _table_rows(paper_weeks_lines(str(paper_dir), "2026-11"))

    # end の欠けた W46 だけが外れ、ほかの11月の週はそのまま
    assert [row.split("|")[1].strip() for row in rows] == ["2026-W45", "2026-W45", "2026-W48"]


def _report(tmp_path) -> str:
    with (
        patch("src.reporting.monthly._load_latest_wf_summary", return_value=(pd.DataFrame(), None)),
        patch(
            "src.reporting.monthly.get_monthly_kpis",
            return_value=MonthlyKPI(
                hit_rate=0.55,
                avg_slippage=0.001,
                drift_count=3,
                diff_summary=_DIFF_SUMMARY,
            ),
        ),
        patch("src.reporting.monthly.get_results_dir", return_value=str(tmp_path)),
    ):
        analytics = InMemoryAnalyticsQuery()
        summary = run_monthly_report(target_month="2026-11", analytics=analytics)
        path = save_monthly_report_to_file(summary, analytics=analytics)
    return open(path, encoding="utf-8").read()


def test_report_appends_section_after_drift(tmp_path):
    _three_months(tmp_path / "paper")

    text = _report(tmp_path)
    lines = text.splitlines()

    assert text.index("## ドリフト状況") < text.index(_SECTION)
    assert lines[lines.index(_SECTION) - 2] == "閾値超過銘柄数: 3"
    assert len(_table_rows(lines)) == 3


_DD_TITLE = "始まりからの最大の落ち込み・年率・Calmar（市場ごとの月の最後の週）"
_DD_HEADER = (
    "| 市場 | 週 | 最大の落ち込み | 年率 | Calmar "
    "| ベンチマークの最大の落ち込み | ベンチマークの年率 | ベンチマークの Calmar |"
)


def _dd(section: dict, values: tuple) -> dict:
    keys = (
        "max_drawdown",
        "annualized_return",
        "calmar",
        "benchmark_max_drawdown",
        "benchmark_annualized_return",
        "benchmark_calmar",
    )
    return {**section, **dict(zip(keys, values))}


def _dd_rows(lines: list[str]) -> list[str]:
    start = lines.index(_DD_HEADER)
    return [line for line in lines[start + 2 :] if line.startswith("|")]


def test_drawdown_table_matches_json(tmp_path):
    paper_dir = tmp_path / "paper"
    _write_week(
        paper_dir,
        "2026-W46",
        "2026-11-09",
        "2026-11-13",
        {
            "jp": _dd(
                _section(0.01, 0.02, -0.01, 0.5, 3),
                (0.130136, 0.069096, 0.530952, 0.12307, 0.079101, 0.642729),
            )
        },
    )

    lines = paper_weeks_lines(str(paper_dir), "2026-11")

    assert _DD_TITLE in lines
    assert _dd_rows(lines) == [
        "| jp | 2026-W46 | 13.01% | 6.91% | 0.53 | 12.31% | 7.91% | 0.64 |",
    ]
    assert lines[-1] == ""
    # 1つ目の表の行は変わらない
    assert _table_rows(lines) == [
        "| 2026-W46 | jp | 2026-11-09 | 2026-11-13 | 1.00% | 2.00% | -1.00% | 50.00% | N/A | 3 |"
    ]


def test_drawdown_table_uses_latest_week_per_market(tmp_path):
    paper_dir = tmp_path / "paper"
    _write_week(
        paper_dir,
        "2026-W46",
        "2026-11-09",
        "2026-11-13",
        {
            "jp": _dd(_section(0.01, 0.02, -0.01, 0.5, 3), (0.1, 0.2, 2.0, 0.1, 0.1, 1.0)),
            "us": _dd(_section(0.01, 0.02, -0.01, 0.5, 3), (0.05, 0.1, 2.0, 0.04, 0.12, 3.0)),
        },
    )
    _write_week(
        paper_dir,
        "2026-W47",
        "2026-11-16",
        "2026-11-20",
        {"jp": _dd(_section(0.01, 0.02, -0.01, 0.5, 3), (0.15, 0.06, 0.4, 0.12, 0.09, 0.75))},
    )

    rows = _dd_rows(paper_weeks_lines(str(paper_dir), "2026-11"))

    # jp は end の遅い W47、us は W47 に無いので自分の最後の W46
    assert rows == [
        "| jp | 2026-W47 | 15.00% | 6.00% | 0.40 | 12.00% | 9.00% | 0.75 |",
        "| us | 2026-W46 | 5.00% | 10.00% | 2.00 | 4.00% | 12.00% | 3.00 |",
    ]


def test_drawdown_null_values_show_na(tmp_path):
    paper_dir = tmp_path / "paper"
    _write_week(
        paper_dir,
        "2026-W46",
        "2026-11-09",
        "2026-11-13",
        {
            "jp": _dd(_section(0.01, 0.02, -0.01, 0.5, 3), (0.1, 0.2, None, 0.1, None, 1.0)),
            "us": _section(0.002, 0.01, -0.001, 0.3, 0),
        },
    )

    rows = _dd_rows(paper_weeks_lines(str(paper_dir), "2026-11"))

    assert rows == [
        "| jp | 2026-W46 | 10.00% | 20.00% | N/A | 10.00% | N/A | 1.00 |",
        "| us | 2026-W46 | N/A | N/A | N/A | N/A | N/A | N/A |",
    ]


def test_old_weeks_without_drawdown_keys_keep_output(tmp_path):
    paper_dir = tmp_path / "paper"
    _three_months(paper_dir)
    # 6つの鍵のある週が前の月にあっても、11月の最後の週に無ければ表は出ない
    _write_week(
        paper_dir,
        "2026-W43",
        "2026-10-19",
        "2026-10-23",
        {"jp": _dd(_section(0.01, 0.02, -0.01, 0.5, 3), (0.1, 0.2, 2.0, 0.1, 0.1, 1.0))},
    )

    lines = paper_weeks_lines(str(paper_dir), "2026-11")

    assert _DD_TITLE not in lines
    assert _DD_HEADER not in lines
    assert lines[-2].startswith("| 2026-W48 |")
    assert lines[-1] == ""


def test_report_parse_unchanged_with_drawdown_table(tmp_path):
    old_dir = tmp_path / "old"
    _three_months(old_dir / "paper")
    new_dir = tmp_path / "new"
    _three_months(new_dir / "paper")
    # 11月の最後の週 W48 に6つの鍵を足す（ほかの値は old と同じ）
    _write_week(
        new_dir / "paper",
        "2026-W48",
        "2026-11-23",
        "2026-11-27",
        {"jp": _dd(_section(None, 0.005, 0.001, 0.4, 1), (0.1, 0.2, 2.0, 0.1, 0.1, 1.0))},
    )

    before = _report(old_dir)
    after = _report(new_dir)

    assert _DD_HEADER in after.splitlines()
    assert _DD_HEADER not in before.splitlines()
    assert parse_monthly_report(after, "2026-11") == parse_monthly_report(before, "2026-11")
    assert parse_monthly_market_rows(after, "2026-11") == parse_monthly_market_rows(
        before, "2026-11"
    )


def test_report_trend_ignores_new_section(tmp_path):
    _three_months(tmp_path / "paper")

    text = _report(tmp_path)
    row = parse_monthly_report(text, "2026-11")
    market_rows = parse_monthly_market_rows(text, "2026-11")

    assert row is not None
    assert row["drift_symbol_count"] == "3"
    assert market_rows is not None
    assert all(r["section"] in ("wf", "baseline") for r in market_rows)
    assert not any(r["market"].startswith("2026-W") for r in market_rows)
