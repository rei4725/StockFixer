"""月報の「紙の売買の週の成績」の節の core_source の印のテスト（#3731）"""

from __future__ import annotations

import json

from src.reporting.monthly_paper_weeks import paper_weeks_lines

_DD_HEADER = (
    "| 市場 | 週 | 最大の落ち込み | 年率 | Calmar "
    "| ベンチマークの最大の落ち込み | ベンチマークの年率 | ベンチマークの Calmar |"
)
_MARKED_US = "us（核 regime の評価額）"


def _section(ticker: str, **extra) -> dict:
    section = {
        "weekly_return": 0.01,
        "benchmark_ticker": ticker,
        "benchmark_return": 0.02,
        "excess_return": -0.01,
        "exposure": 0.5,
        "fills": 3,
        "max_drawdown": 0.1,
        "annualized_return": 0.2,
        "calmar": 2.0,
        "benchmark_max_drawdown": 0.1,
        "benchmark_annualized_return": 0.1,
        "benchmark_calmar": 1.0,
    }
    section.update(extra)
    return section


def _write(paper_dir, week: str, start: str, end: str, markets: dict, **extra) -> None:
    paper_dir.mkdir(parents=True, exist_ok=True)
    report = {"week": week, "start": start, "end": end, "markets": markets, **extra}
    (paper_dir / f"{week}.json").write_text(json.dumps(report), encoding="utf-8")


def _table_rows(lines: list[str]) -> list[str]:
    return [line for line in lines if line.startswith("| 2026-W")]


def _dd_rows(lines: list[str]) -> list[str]:
    start = lines.index(_DD_HEADER)
    return [line for line in lines[start + 2 :] if line.startswith("|")]


def test_marked_us_row_in_both_tables(tmp_path):
    paper_dir = tmp_path / "paper"
    _write(
        paper_dir,
        "2026-W46",
        "2026-11-09",
        "2026-11-13",
        {
            "jp": _section("^N225"),
            "us": _section("^GSPC", core_source="regime_leverage_log"),
        },
    )

    lines = paper_weeks_lines(str(paper_dir), "2026-11")

    assert _table_rows(lines) == [
        "| 2026-W46 | jp | 2026-11-09 | 2026-11-13 | 1.00% | 2.00% | -1.00% | 50.00% | N/A | 3 |",
        f"| 2026-W46 | {_MARKED_US} | 2026-11-09 | 2026-11-13 | 1.00% | 2.00% | -1.00% "
        "| 50.00% | N/A | 3 |",
    ]
    assert _dd_rows(lines) == [
        "| jp | 2026-W46 | 10.00% | 20.00% | 2.00 | 10.00% | 10.00% | 1.00 |",
        f"| {_MARKED_US} | 2026-W46 | 10.00% | 20.00% | 2.00 | 10.00% | 10.00% | 1.00 |",
    ]


def test_null_and_missing_core_source_rows_are_plain(tmp_path):
    paper_dir = tmp_path / "paper"
    _write(
        paper_dir,
        "2026-W46",
        "2026-11-09",
        "2026-11-13",
        {"us": _section("^GSPC", core_source="regime_leverage_log")},
    )
    # null の週
    _write(
        paper_dir,
        "2026-W47",
        "2026-11-16",
        "2026-11-20",
        {"us": _section("^GSPC", core_source=None)},
    )
    # 鍵の無い週（月の最後の週なので2つ目の表はこの週）
    _write(paper_dir, "2026-W48", "2026-11-23", "2026-11-27", {"us": _section("^GSPC")})

    lines = paper_weeks_lines(str(paper_dir), "2026-11")

    assert [row.split("|")[2].strip() for row in _table_rows(lines)] == [
        _MARKED_US,
        "us",
        "us",
    ]
    assert _dd_rows(lines) == [
        "| us | 2026-W48 | 10.00% | 20.00% | 2.00 | 10.00% | 10.00% | 1.00 |",
    ]


def test_marked_latest_week_marks_drawdown_row(tmp_path):
    paper_dir = tmp_path / "paper"
    _write(paper_dir, "2026-W46", "2026-11-09", "2026-11-13", {"us": _section("^GSPC")})
    _write(
        paper_dir,
        "2026-W47",
        "2026-11-16",
        "2026-11-20",
        {"us": _section("^GSPC", core_source="regime_leverage_log")},
    )

    lines = paper_weeks_lines(str(paper_dir), "2026-11")

    assert [row.split("|")[2].strip() for row in _table_rows(lines)] == ["us", _MARKED_US]
    assert _dd_rows(lines) == [
        f"| {_MARKED_US} | 2026-W47 | 10.00% | 20.00% | 2.00 | 10.00% | 10.00% | 1.00 |",
    ]


def test_other_core_source_value_is_plain(tmp_path):
    paper_dir = tmp_path / "paper"
    _write(
        paper_dir,
        "2026-W46",
        "2026-11-09",
        "2026-11-13",
        {"us": _section("^GSPC", core_source="other")},
    )

    lines = paper_weeks_lines(str(paper_dir), "2026-11")

    assert [row.split("|")[2].strip() for row in _table_rows(lines)] == ["us"]
    assert _dd_rows(lines)[0].startswith("| us | 2026-W46 |")
