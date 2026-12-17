"""出力 invariant の違反の1件1行の表（#3462）のテスト。"""

import json
import sys
from datetime import datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.orchestration.jobs.invariant_record import write_prediction_invariants_record
from src.reporting.prediction_invariant_violations import (
    COLUMNS,
    build_prediction_invariant_violations,
    format_prediction_invariant_violations_csv,
    format_prediction_invariant_violations_markdown,
    load_prediction_invariant_violations,
)

JST = ZoneInfo("Asia/Tokyo")

A4_JP = {
    "id": "A-4",
    "description": "jp: 予想の下げが 249/249 で線 0.95 を超えた",
    "observed": 1.0,
    "threshold": 0.95,
}
A4_US = {
    "id": "A-4",
    "description": "us: 予想の下げが 531/531 で線 0.95 を超えた",
    "observed": 1.0,
    "threshold": 0.95,
}
B3 = {
    "id": "B-3",
    "description": "予想の変化率の散らばりが線を超えた",
    "observed": 2.0014739906792096,
    "threshold": 2.0,
}


def _rows(market: str, diffs: list[float]) -> list[SimpleNamespace]:
    return [SimpleNamespace(market=market, diff_ratio=d) for d in diffs]


def _write(tmp_path, day: int, violations: list[dict]) -> None:
    # 書く側の関数で、本番と同じ形の記録を作る
    details = {"symbol_count": 3, "violations": violations}
    write_prediction_invariants_record(
        [v["id"] for v in violations],
        details,
        _rows("jp", [-0.01, -0.02]) + _rows("us", [-0.01]),
        out_dir=str(tmp_path),
        now=datetime(2026, 12, day, 18, 0, tzinfo=JST),
    )


def _write_three_days(tmp_path) -> None:
    _write(tmp_path, 16, [B3])  # 12-16 の形: 違反1件、線をわずかに超えた
    _write(tmp_path, 14, [])  # 違反0件
    _write(tmp_path, 15, [A4_JP, A4_US])  # 12-15 の形: 違反2件


def test_one_row_per_violation_in_date_order(tmp_path):
    _write_three_days(tmp_path)
    df = load_prediction_invariant_violations(str(tmp_path))

    assert list(df.columns) == COLUMNS
    assert len(df) == 3
    assert list(df["date"]) == ["2026-12-15", "2026-12-15", "2026-12-16"]
    assert list(df["id"]) == ["A-4", "A-4", "B-3"]
    assert list(df["description"]) == [
        A4_JP["description"],
        A4_US["description"],
        B3["description"],
    ]
    assert list(df["observed"]) == [1.0, 1.0, 2.0014739906792096]
    assert list(df["threshold"]) == [0.95, 0.95, 2.0]
    assert df["excess"].iloc[0] == pytest.approx(0.05)
    assert df["excess"].iloc[2] == pytest.approx(0.0014739906792096)


def test_no_details_bad_json_and_non_numeric_observed(tmp_path):
    _write_three_days(tmp_path)
    (tmp_path / "2026-12-10.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "2026-12-11.json").write_text("[1, 2]", encoding="utf-8")
    no_details = {"date": "2026-12-12", "violation_ids": ["A-4"]}
    (tmp_path / "2026-12-12.json").write_text(json.dumps(no_details), encoding="utf-8")
    no_list = {"violation_ids": ["A-4"], "details": {"violations": "A-4"}}
    (tmp_path / "2026-12-13.json").write_text(json.dumps(no_list), encoding="utf-8")
    odd = {
        "violation_ids": ["B-1", "B-2"],
        "details": {
            "violations": [
                {"id": "B-1", "observed": "多い", "threshold": 0.5},
                {"id": "B-2", "observed": True},
                "B-9",
            ]
        },
    }
    (tmp_path / "2026-12-17.json").write_text(json.dumps(odd), encoding="utf-8")

    df = load_prediction_invariant_violations(str(tmp_path))

    # 壊れた JSON・配列・details の無い記録・違反0件の日は行を作らない
    assert list(df["date"]) == ["2026-12-15", "2026-12-15", "2026-12-16"] + ["2026-12-17"] * 2
    b1, b2 = df.iloc[3], df.iloc[4]
    assert b1["id"] == "B-1" and pd.isna(b1["observed"]) and b1["threshold"] == 0.5
    assert pd.isna(b1["excess"]) and pd.isna(b1["description"])
    assert b2["id"] == "B-2" and pd.isna(b2["observed"]) and pd.isna(b2["threshold"])
    lines = format_prediction_invariant_violations_csv(df).splitlines()
    assert lines[-2] == "2026-12-17,B-1,null,0.5,null,null"
    assert lines[-1] == "2026-12-17,B-2,null,null,null,null"


def test_value_kinds_read_as_before_json_reports():
    # #3526: _number と _text を json_reports の部品へ寄せても、値の読み方が変わらないこと
    violations = [
        {"id": "I-1", "observed": 3, "threshold": 1, "description": "int"},
        {"id": "F-1", "observed": 1.5, "threshold": 0.25, "description": ""},
        {"id": "N-1", "observed": float("nan"), "threshold": 0.5, "description": 7},
        {"id": "B-1", "observed": True, "threshold": False, "description": None},
        {"id": "S-1", "observed": "1.0", "threshold": "0.5", "description": ["x"]},
        {"id": 5, "description": {"k": "v"}},
        {"id": None, "observed": 2, "threshold": float("nan")},
    ]
    df = build_prediction_invariant_violations(
        [("2026-12-18", {"details": {"violations": violations}})]
    )

    assert list(df.columns) == COLUMNS
    assert [str(t) for t in df[["observed", "threshold", "excess"]].dtypes] == ["float64"] * 3
    i1, f1, n1, b1, s1, x1, x2 = (df.iloc[k] for k in range(7))
    # int は float にし、差も float
    assert (i1["observed"], i1["threshold"], i1["excess"]) == (3.0, 1.0, 2.0)
    assert isinstance(i1["observed"], float) and i1["description"] == "int"
    assert (f1["observed"], f1["threshold"], f1["excess"]) == (1.5, 0.25, 1.25)
    # 空の文字列は欠けにしない
    assert f1["description"] == ""
    # NaN は数として残し、差も NaN。文字でない description は欠け
    assert pd.isna(n1["observed"]) and n1["threshold"] == 0.5 and pd.isna(n1["excess"])
    assert pd.isna(n1["description"])
    # 真偽値・文字の数は欠け
    for row in (b1, s1):
        assert pd.isna(row["observed"]) and pd.isna(row["threshold"]) and pd.isna(row["excess"])
        assert pd.isna(row["description"])
    # 文字でない id と description、無い observed・threshold は欠け
    assert pd.isna(x1["id"]) and pd.isna(x1["description"]) and pd.isna(x1["observed"])
    assert pd.isna(x2["id"]) and x2["observed"] == 2.0 and pd.isna(x2["threshold"])
    lines = format_prediction_invariant_violations_csv(df).splitlines()
    assert lines[1] == "2026-12-18,I-1,3.0,1.0,2.0,int"
    assert lines[6] == "2026-12-18,null,null,null,null,null"


def test_only_no_violation_days_give_no_data(tmp_path):
    _write(tmp_path, 14, [])
    df = load_prediction_invariant_violations(str(tmp_path))
    assert len(df) == 0 and list(df.columns) == COLUMNS
    assert format_prediction_invariant_violations_markdown(df) == "データなし"


def test_cli_markdown_csv_and_tail(tmp_path, monkeypatch, capsys):
    import run_prediction_invariant_violations as cli

    _write_three_days(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["run_prediction_invariant_violations.py", "--dir", str(tmp_path)]
    )
    cli.main()
    text = capsys.readouterr().out
    assert "| date | id | observed | threshold | excess | description |" in text
    assert text.count("| 2026-12-15 | A-4 |") == 2
    # Markdown は既存の表の整え方で有効数字4桁に丸める。差の列で線をわずかに超えたと読める
    assert "| 2026-12-16 | B-3 | 2.001 | 2 | 0.001474 |" in text
    assert "2026-12-14" not in text

    out = tmp_path / "out" / "violations.csv"
    out.parent.mkdir()
    argv = ["run_prediction_invariant_violations.py", "--dir", str(tmp_path), "--tail", "2"]
    argv += ["--format", "csv", "--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    assert capsys.readouterr().out == ""
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join(COLUMNS)
    # 直近2日は 12-15 と 12-16（違反2件と1件）
    assert [line.split(",")[:2] for line in lines[1:]] == [
        ["2026-12-15", "A-4"],
        ["2026-12-15", "A-4"],
        ["2026-12-16", "B-3"],
    ]

    # 直近1日は 12-16 の B-3 だけ
    argv = ["run_prediction_invariant_violations.py", "--dir", str(tmp_path), "--tail", "1"]
    argv += ["--format", "csv"]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2 and lines[1].startswith("2026-12-16,B-3,2.0014739906792096,2.0,")


def test_cli_tail_on_no_violation_day_prints_no_data(tmp_path, monkeypatch, capsys):
    import run_prediction_invariant_violations as cli

    _write(tmp_path, 15, [A4_JP])
    _write(tmp_path, 16, [])
    argv = ["run_prediction_invariant_violations.py", "--dir", str(tmp_path), "--tail", "1"]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    assert capsys.readouterr().out == "データなし\n"
