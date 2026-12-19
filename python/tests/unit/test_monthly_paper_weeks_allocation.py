"""月報の「紙の売買の週の成績」の節の cores.allocation の行のテスト（#3693）"""

from __future__ import annotations

import json

from src.reporting.monthly_paper_weeks import paper_weeks_lines

_DD_TITLE = "始まりからの最大の落ち込み・年率・Calmar（市場ごとの月の最後の週）"
_DD_HEADER = (
    "| 市場 | 週 | 最大の落ち込み | 年率 | Calmar "
    "| ベンチマークの最大の落ち込み | ベンチマークの年率 | ベンチマークの Calmar |"
)


def _jp(dd: bool = False) -> dict:
    section = {
        "weekly_return": 0.01,
        "benchmark_ticker": "^N225",
        "benchmark_return": 0.02,
        "excess_return": -0.01,
        "exposure": 0.5,
        "fills": 3,
    }
    if dd:
        section.update(
            {
                "max_drawdown": 0.1,
                "annualized_return": 0.2,
                "calmar": 2.0,
                "benchmark_max_drawdown": 0.1,
                "benchmark_annualized_return": 0.1,
                "benchmark_calmar": 1.0,
            }
        )
    return section


def _allocation() -> dict:
    """書く側（paper_weekly_allocation.py・paper_equity.py）が cores.allocation に書く鍵。"""
    return {
        "weekly_return": 0.0123,
        "exposure": 0.8,
        "max_exposure": 0.95,
        "fills": 4,
        "benchmark_ticker": "^GSPC",
        "max_drawdown": 0.08,
        "annualized_return": 0.16,
        "calmar": 2.0,
        "benchmark_max_drawdown": 0.12,
        "benchmark_annualized_return": 0.09,
        "benchmark_calmar": 0.75,
    }


def _write(paper_dir, week: str, start: str, end: str, markets: dict, **extra) -> None:
    paper_dir.mkdir(parents=True, exist_ok=True)
    report = {"week": week, "start": start, "end": end, "markets": markets, **extra}
    (paper_dir / f"{week}.json").write_text(json.dumps(report), encoding="utf-8")


def _table_rows(lines: list[str]) -> list[str]:
    return [line for line in lines if line.startswith("| 2026-W")]


def _dd_rows(lines: list[str]) -> list[str]:
    start = lines.index(_DD_HEADER)
    return [line for line in lines[start + 2 :] if line.startswith("|")]


def test_allocation_rows_in_week_table_and_drawdown_table(tmp_path):
    paper_dir = tmp_path / "paper"
    _write(
        paper_dir,
        "2026-W46",
        "2026-11-09",
        "2026-11-13",
        {"jp": _jp(dd=True)},
        cores={"allocation": _allocation()},
    )

    lines = paper_weeks_lines(str(paper_dir), "2026-11")

    # allocation はベンチマークの騰落率・超過の値が無いので N/A
    assert _table_rows(lines) == [
        "| 2026-W46 | allocation | 2026-11-09 | 2026-11-13 | 1.23% | N/A | N/A "
        "| 80.00% | 95.00% | 4 |",
        "| 2026-W46 | jp | 2026-11-09 | 2026-11-13 | 1.00% | 2.00% | -1.00% | 50.00% | N/A | 3 |",
    ]
    assert _DD_TITLE in lines
    assert _dd_rows(lines) == [
        "| allocation | 2026-W46 | 8.00% | 16.00% | 2.00 | 12.00% | 9.00% | 0.75 |",
        "| jp | 2026-W46 | 10.00% | 20.00% | 2.00 | 10.00% | 10.00% | 1.00 |",
    ]
    assert lines[-1] == ""


def test_allocation_drawdown_uses_latest_week_with_allocation(tmp_path):
    paper_dir = tmp_path / "paper"
    _write(
        paper_dir,
        "2026-W46",
        "2026-11-09",
        "2026-11-13",
        {"jp": _jp()},
        cores={"allocation": _allocation()},
    )
    # 次の週は allocation が null なので、allocation の最後の週は W46 のまま
    _write(
        paper_dir,
        "2026-W47",
        "2026-11-16",
        "2026-11-20",
        {"jp": _jp()},
        cores={"allocation": None},
    )

    lines = paper_weeks_lines(str(paper_dir), "2026-11")

    assert [row.split("|")[2].strip() for row in _table_rows(lines)] == [
        "allocation",
        "jp",
        "jp",
    ]
    assert _dd_rows(lines) == [
        "| allocation | 2026-W46 | 8.00% | 16.00% | 2.00 | 12.00% | 9.00% | 0.75 |",
        "| jp | 2026-W47 | N/A | N/A | N/A | N/A | N/A | N/A |",
    ]


def test_null_and_missing_cores_keep_section_unchanged(tmp_path):
    plain_dir = tmp_path / "plain" / "paper"
    cores_dir = tmp_path / "cores" / "paper"
    for paper_dir, null_extra, missing_extra in (
        (plain_dir, {}, {}),
        (cores_dir, {"cores": {"allocation": None}}, {"cores": {}}),
    ):
        _write(paper_dir, "2026-W46", "2026-11-09", "2026-11-13", {"jp": _jp()}, **null_extra)
        _write(
            paper_dir,
            "2026-W47",
            "2026-11-16",
            "2026-11-20",
            {"jp": _jp(dd=True)},
            **missing_extra,
        )
        # cores の鍵そのものが無い週
        _write(paper_dir, "2026-W48", "2026-11-23", "2026-11-27", {"jp": _jp()})

    plain = paper_weeks_lines(str(plain_dir), "2026-11")
    with_cores = paper_weeks_lines(str(cores_dir), "2026-11")

    assert with_cores == plain
    assert not any("allocation" in line for line in with_cores)
