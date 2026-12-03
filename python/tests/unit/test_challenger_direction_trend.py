"""Challenger の影の予想の向きの日次の記録の流れの表（#2517）のテスト。"""

import json
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from src.orchestration.jobs.challenger_direction_record import write_challenger_direction_record
from src.prediction.types import PredictionResult
from src.reporting.challenger_direction_trend import (
    BASE_COLUMNS,
    format_challenger_direction_csv,
    format_challenger_direction_markdown,
    load_challenger_direction_trend,
)

JST = ZoneInfo("Asia/Tokyo")


def _rows(market: str, diffs: list[float]) -> list[PredictionResult]:
    return [
        PredictionResult(
            market=market,
            symbol=f"{market}{i}",
            current_price=100.0,
            avg_pred_price=100.0,
            diff_ratio=d,
            model_count=2,
        )
        for i, d in enumerate(diffs)
    ]


def _write_two_days(tmp_path) -> None:
    # 12-02: jp の 20 銘柄すべてが上げ（A-4 の線で偏り）。12-01: 向きが混じる。
    # 書く側の関数でそのままの形を作る
    write_challenger_direction_record(
        _rows("jp", [0.01] * 20) + _rows("us", [0.01, 0.02]),
        out_dir=str(tmp_path),
        now=datetime(2026, 12, 2, 18, 0, tzinfo=JST),
    )
    write_challenger_direction_record(
        _rows("jp", [0.01, -0.02, 0.0]) + _rows("us", [-0.01, 0.02]),
        out_dir=str(tmp_path),
        now=datetime(2026, 12, 1, 18, 0, tzinfo=JST),
    )


def test_two_days_in_date_order_with_shares_from_counts(tmp_path):
    _write_two_days(tmp_path)
    df = load_challenger_direction_trend(str(tmp_path))

    assert list(df["date"]) == ["2026-12-01", "2026-12-02"]
    assert list(df.columns) == BASE_COLUMNS + ["up_share_jp", "total_jp", "up_share_us", "total_us"]
    for _, row in df.iterrows():
        data = json.loads((tmp_path / f"{row['date']}.json").read_text(encoding="utf-8"))
        for market in ("jp", "us"):
            counts = data["direction_counts"][market]
            assert row[f"total_{market}"] == counts["total"]
            assert row[f"up_share_{market}"] == counts["up"] / counts["total"]
    first, second = df.iloc[0], df.iloc[1]
    assert first["up_share_jp"] == 1 / 3 and first["up_share_us"] == 0.5
    assert second["up_share_jp"] == 1.0 and second["up_share_us"] == 1.0


def test_biased_day_and_unbiased_day_are_distinct(tmp_path):
    _write_two_days(tmp_path)
    df = load_challenger_direction_trend(str(tmp_path))
    for _, row in df.iterrows():
        data = json.loads((tmp_path / f"{row['date']}.json").read_text(encoding="utf-8"))
        assert row["biased_markets"] == ",".join(data["biased_markets"])
    assert df.iloc[0]["biased_markets"] == ""
    assert df.iloc[1]["biased_markets"] == "jp"
    assert list(df["total_jp"]) == [3, 20]


def test_skips_bad_files_and_nulls_missing_direction_counts(tmp_path):
    _write_two_days(tmp_path)
    (tmp_path / "2026-11-28.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "2026-11-29.json").write_text("[1, 2]", encoding="utf-8")
    (tmp_path / "latest.json").write_text(json.dumps({"biased_markets": []}), encoding="utf-8")
    old = {"date": "2026-11-30", "biased_markets": ["jp"]}
    (tmp_path / "2026-11-30.json").write_text(json.dumps(old), encoding="utf-8")

    df = load_challenger_direction_trend(str(tmp_path))

    assert list(df["date"]) == ["2026-11-30", "2026-12-01", "2026-12-02"]
    row = df.iloc[0]
    for column in ("up_share_jp", "total_jp", "up_share_us", "total_us"):
        assert pd.isna(row[column]), column
    assert row["biased_markets"] == "jp"
    csv_first = format_challenger_direction_csv(df).splitlines()[1]
    assert csv_first == "2026-11-30,jp,null,null,null,null"
    assert "| 2026-11-30 | jp | null |" in format_challenger_direction_markdown(df)


def test_missing_biased_markets_is_null_not_empty(tmp_path):
    record = {"direction_counts": {"jp": {"total": 2, "up": 1}}}
    (tmp_path / "2026-12-01.json").write_text(json.dumps(record), encoding="utf-8")
    df = load_challenger_direction_trend(str(tmp_path))
    row = df.iloc[0]
    assert pd.isna(row["biased_markets"])
    assert row["up_share_jp"] == 0.5 and row["total_jp"] == 2
    assert pd.isna(row["up_share_us"]) and pd.isna(row["total_us"])


def test_cli_tail_and_csv(tmp_path, monkeypatch, capsys):
    import run_challenger_direction_trend as cli

    _write_two_days(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_challenger_direction_trend.py", "--dir", str(tmp_path)])
    cli.main()
    text = capsys.readouterr().out
    assert "| 2026-12-01 |" in text and "| 2026-12-02 |" in text

    out = tmp_path / "out" / "trend.csv"
    out.parent.mkdir()
    argv = ["run_challenger_direction_trend.py", "--dir", str(tmp_path), "--tail", "1"]
    argv += ["--format", "csv", "--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0].split(",")[: len(BASE_COLUMNS)] == BASE_COLUMNS
    assert len(lines) == 2 and lines[1].startswith("2026-12-02,")


def test_cli_empty_dir_prints_no_data(tmp_path, monkeypatch, capsys):
    import run_challenger_direction_trend as cli

    monkeypatch.setattr(sys, "argv", ["run_challenger_direction_trend.py", "--dir", str(tmp_path)])
    cli.main()
    assert capsys.readouterr().out == "データなし\n"
