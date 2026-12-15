"""月報の「予想の向き」の節の、上げの割合や violation_ids が欠けた記録のテスト（#3406）。

test_monthly_direction.py の記録は、どの日もどれかの市場に上げの割合があった。ここでは
direction_counts の無い記録・total が 0 の記録・violation_ids の無い記録で、表を出さずに
A-4 の行だけを書く枝と、片方の市場だけ欠けた月に行を出さない枝を留める。
"""

from __future__ import annotations

import json

from src.reporting.monthly_direction import direction_lines

_SECTION = "## 予想の向き"
_HEADER = "| モデル | 市場 | 記録の日数 | 上げの割合の平均 | 最小 | 最大 | 偏った日数 |"
_SEPARATOR = "|---|---|---|---|---|---|---|"


def _write(record_dir, date: str, record: dict) -> None:
    record_dir.mkdir(parents=True, exist_ok=True)
    (record_dir / f"{date}.json").write_text(json.dumps(record), encoding="utf-8")


def _lines(tmp_path) -> list[str]:
    return direction_lines(
        str(tmp_path / "prediction_invariants"),
        str(tmp_path / "challenger_direction"),
        "2026-11",
    )


def test_all_shares_missing_writes_only_a4_line(tmp_path):
    record_dir = tmp_path / "prediction_invariants"
    # direction_counts の無い日
    _write(record_dir, "2026-11-02", {"violation_ids": ["A-4"]})
    # 両方の市場の total が 0 の日
    _write(
        record_dir,
        "2026-11-03",
        {
            "violation_ids": [],
            "direction_counts": {
                "jp": {"up": 0, "down": 0, "total": 0},
                "us": {"up": 0, "down": 0, "total": 0},
            },
        },
    )
    # jp の total が 0 で、us の記録が無い日
    _write(
        record_dir,
        "2026-11-04",
        {"violation_ids": ["A-4", "B-1"], "direction_counts": {"jp": {"up": 0, "total": 0}}},
    )

    lines = _lines(tmp_path)

    # 表の行は0なので見出しを出さず、A-4 の行の分母は欠けた日も数えた 3 日
    assert lines == [
        _SECTION,
        "",
        "production の偏った日数（A-4、市場の区別なし）: 2 / 3 日",
        "",
    ]
    assert _HEADER not in lines
    assert _SEPARATOR not in lines


def test_missing_violation_ids_counts_in_denominator_only(tmp_path):
    record_dir = tmp_path / "prediction_invariants"
    # violation_ids の無い日（A-4 には数えない）
    _write(
        record_dir,
        "2026-11-02",
        {"direction_counts": {"jp": {"up": 0, "total": 100}, "us": {"up": 0, "total": 100}}},
    )
    _write(
        record_dir,
        "2026-11-03",
        {
            "violation_ids": ["A-4"],
            "direction_counts": {"jp": {"up": 100, "total": 100}, "us": {"up": 50, "total": 100}},
        },
    )
    # violation_ids がリストでない日も無いとみなす
    _write(
        record_dir,
        "2026-11-04",
        {
            "violation_ids": "A-4",
            "direction_counts": {"jp": {"up": 20, "total": 100}, "us": {"up": 40, "total": 100}},
        },
    )

    lines = _lines(tmp_path)

    # jp: 0・100・20 → 平均 40%、us: 0・50・40 → 平均 30%
    assert lines == [
        _SECTION,
        "",
        _HEADER,
        _SEPARATOR,
        "| production | jp | 3 | 40.00% | 0.00% | 100.00% | - |",
        "| production | us | 3 | 30.00% | 0.00% | 50.00% | - |",
        "",
        "production の偏った日数（A-4、市場の区別なし）: 1 / 3 日",
        "",
    ]


def test_one_market_all_missing_skips_only_that_market(tmp_path):
    production_dir = tmp_path / "prediction_invariants"
    # production は jp が全部欠ける（記録なし・total 0）
    _write(
        production_dir,
        "2026-11-02",
        {"violation_ids": ["A-4"], "direction_counts": {"us": {"up": 50, "total": 100}}},
    )
    _write(
        production_dir,
        "2026-11-03",
        {
            "violation_ids": [],
            "direction_counts": {"jp": {"up": 0, "total": 0}, "us": {"up": 25, "total": 100}},
        },
    )
    challenger_dir = tmp_path / "challenger_direction"
    # challenger は us が全部欠ける（記録なし・total 0）
    _write(
        challenger_dir,
        "2026-11-02",
        {
            "biased_markets": ["jp", "us"],
            "direction_counts": {"jp": {"up": 20, "total": 100}, "us": {"up": 0, "total": 0}},
        },
    )
    _write(
        challenger_dir,
        "2026-11-03",
        {"biased_markets": [], "direction_counts": {"jp": {"up": 40, "total": 100}}},
    )

    lines = _lines(tmp_path)

    # production us: 50・25 → 平均 37.5%、challenger jp: 20・40 → 平均 30%、偏りは 11-02 の1日
    assert lines == [
        _SECTION,
        "",
        _HEADER,
        _SEPARATOR,
        "| production | us | 2 | 37.50% | 25.00% | 50.00% | - |",
        "| challenger | jp | 2 | 30.00% | 20.00% | 40.00% | 1 |",
        "",
        "production の偏った日数（A-4、市場の区別なし）: 1 / 2 日",
        "",
    ]
