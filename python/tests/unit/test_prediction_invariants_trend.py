"""出力 invariant の日次の記録の流れの表（#2458）のテスト。"""

import json
import sys
from datetime import datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd

from src.orchestration.jobs.invariant_record import write_prediction_invariants_record
from src.reporting.prediction_invariants_trend import (
    BASE_COLUMNS,
    format_prediction_invariants_csv,
    format_prediction_invariants_markdown,
    load_prediction_invariants_trend,
)

JST = ZoneInfo("Asia/Tokyo")


def _rows(market: str, diffs: list[float]) -> list[SimpleNamespace]:
    return [SimpleNamespace(market=market, diff_ratio=d) for d in diffs]


def _details(symbol_count: int, violations: list[str]) -> dict:
    return {
        "compared_with_previous": True,
        "symbol_count": symbol_count,
        "median_model_count": 3.0,
        "diff_ratio_stdev": 0.012,
        "violations": [
            {"id": v, "description": "", "observed": 1.0, "threshold": 0.95} for v in violations
        ],
    }


def _write_two_days(tmp_path) -> None:
    # 12-02: 全銘柄が上げ（A-4）。12-01: 違反なし。書く側の関数でそのままの形を作る
    write_prediction_invariants_record(
        ["A-4"],
        _details(5, ["A-4"]),
        _rows("jp", [0.01, 0.02, 0.03]) + _rows("us", [0.01, 0.02]),
        out_dir=str(tmp_path),
        now=datetime(2026, 12, 2, 18, 0, tzinfo=JST),
    )
    write_prediction_invariants_record(
        [],
        _details(4, []),
        _rows("jp", [0.01, -0.02, 0.0]) + _rows("us", [-0.01]),
        out_dir=str(tmp_path),
        now=datetime(2026, 12, 1, 18, 0, tzinfo=JST),
    )


def test_two_days_in_date_order_with_shares_from_counts(tmp_path):
    _write_two_days(tmp_path)
    df = load_prediction_invariants_trend(str(tmp_path))

    assert list(df["date"]) == ["2026-12-01", "2026-12-02"]
    assert list(df.columns) == BASE_COLUMNS + ["up_share_jp", "total_jp", "up_share_us", "total_us"]
    for _, row in df.iterrows():
        data = json.loads((tmp_path / f"{row['date']}.json").read_text(encoding="utf-8"))
        for market in ("jp", "us"):
            counts = data["direction_counts"][market]
            assert row[f"total_{market}"] == counts["total"]
            assert row[f"up_share_{market}"] == counts["up"] / counts["total"]
    first, second = df.iloc[0], df.iloc[1]
    assert first["violation_ids"] == ""
    assert second["violation_ids"] == "A-4"
    assert second["up_share_jp"] == 1.0 and second["up_share_us"] == 1.0
    assert first["up_share_jp"] == 1 / 3 and first["up_share_us"] == 0.0
    assert list(df["symbol_count"]) == [4, 5]
    assert bool(second["compared_with_previous"]) is True


def test_skips_bad_files_and_nulls_missing_direction_counts(tmp_path):
    _write_two_days(tmp_path)
    (tmp_path / "2026-11-28.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "2026-11-29.json").write_text("[1, 2]", encoding="utf-8")
    (tmp_path / "latest.json").write_text(json.dumps({"violation_ids": []}), encoding="utf-8")
    old = {"date": "2026-11-30", "violation_ids": ["B-1"], "details": {"symbol_count": 2}}
    (tmp_path / "2026-11-30.json").write_text(json.dumps(old), encoding="utf-8")

    df = load_prediction_invariants_trend(str(tmp_path))

    assert list(df["date"]) == ["2026-11-30", "2026-12-01", "2026-12-02"]
    row = df.iloc[0]
    for column in ("up_share_jp", "total_jp", "up_share_us", "total_us", "diff_ratio_stdev"):
        assert pd.isna(row[column]), column
    assert row["violation_ids"] == "B-1"
    assert row["symbol_count"] == 2
    csv_first = format_prediction_invariants_csv(df).splitlines()[1]
    assert csv_first.endswith(",null,null,null,null")
    assert "| 2026-11-30 | B-1 | 2 | null |" in format_prediction_invariants_markdown(df)


def test_market_missing_from_counts_is_null_and_extra_market_added(tmp_path):
    record = {
        "violation_ids": [],
        "details": {},
        "direction_counts": {"jp": {"total": 2, "up": 1}, "hk": {"total": 0, "up": 0}},
    }
    (tmp_path / "2026-12-01.json").write_text(json.dumps(record), encoding="utf-8")
    df = load_prediction_invariants_trend(str(tmp_path))
    assert list(df.columns)[-2:] == ["up_share_hk", "total_hk"]
    row = df.iloc[0]
    assert row["up_share_jp"] == 0.5
    assert pd.isna(row["up_share_us"]) and pd.isna(row["total_us"])
    assert row["total_hk"] == 0 and pd.isna(row["up_share_hk"])


def test_cli_tail_and_csv(tmp_path, monkeypatch, capsys):
    import run_prediction_invariants_trend as cli

    _write_two_days(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_prediction_invariants_trend.py", "--dir", str(tmp_path)])
    cli.main()
    text = capsys.readouterr().out
    assert "| 2026-12-01 |" in text and "| 2026-12-02 |" in text

    out = tmp_path / "out" / "trend.csv"
    out.parent.mkdir()
    argv = ["run_prediction_invariants_trend.py", "--dir", str(tmp_path), "--tail", "1"]
    argv += ["--format", "csv", "--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0].split(",")[: len(BASE_COLUMNS)] == BASE_COLUMNS
    assert len(lines) == 2 and lines[1].startswith("2026-12-02,A-4,5,")


def test_cli_empty_dir_prints_no_data(tmp_path, monkeypatch, capsys):
    import run_prediction_invariants_trend as cli

    monkeypatch.setattr(sys, "argv", ["run_prediction_invariants_trend.py", "--dir", str(tmp_path)])
    cli.main()
    assert capsys.readouterr().out == "データなし\n"
