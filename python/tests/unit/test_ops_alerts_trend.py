"""運用アラートの日次の記録の流れの表（#2847）のテスト。"""

import json
import logging
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from src.orchestration.jobs.alert_record import write_ops_alerts_record
from src.reporting.ops_alerts_trend import (
    BASE_COLUMNS,
    DEFAULT_RULE_IDS,
    format_ops_alerts_csv,
    format_ops_alerts_markdown,
    load_ops_alerts_trend,
    rule_columns,
)
from src.utils.alert_types import AlertDispatch, AlertResult

JST = ZoneInfo("Asia/Tokyo")


def _results(counts: dict[str, int], triggered: set[str]) -> list[AlertResult]:
    return [
        AlertResult(
            rule_id=rid,
            name=f"rule {rid}",
            triggered=rid in triggered,
            consecutive_count=count,
            threshold=3,
        )
        for rid, count in counts.items()
    ]


def _write_two_days(tmp_path) -> None:
    # 12-02: 損失上限が3日続いて成立し、送れなかった。12-01: 成立なしで送らず。書く側の関数で形を作る
    counts_2 = {rid: 0 for rid in DEFAULT_RULE_IDS} | {"NF-303-1": 3, "NF-303-2": 1}
    write_ops_alerts_record(
        _results(counts_2, {"NF-303-1"}),
        AlertDispatch.FAILED,
        out_dir=str(tmp_path),
        now=datetime(2026, 12, 2, 18, 0, tzinfo=JST),
    )
    counts_1 = {rid: 0 for rid in DEFAULT_RULE_IDS} | {"NF-303-1": 2}
    write_ops_alerts_record(
        _results(counts_1, set()),
        AlertDispatch.NOT_SENT,
        out_dir=str(tmp_path),
        now=datetime(2026, 12, 1, 18, 0, tzinfo=JST),
    )


def test_two_days_in_date_order_with_rule_cells(tmp_path):
    _write_two_days(tmp_path)
    df = load_ops_alerts_trend(str(tmp_path))

    assert list(df["date"]) == ["2026-12-01", "2026-12-02"]
    assert list(df.columns) == BASE_COLUMNS + rule_columns(list(DEFAULT_RULE_IDS))
    assert list(df["dispatch"]) == ["not_sent", "failed"]
    assert list(df["triggered_rule_ids"]) == ["", "NF-303-1"]
    assert list(df["count_NF-303-1"]) == [2, 3]
    assert list(df["count_NF-303-2"]) == [0, 1]
    assert [bool(v) for v in df["triggered_NF-303-1"]] == [False, True]
    assert bool(df.iloc[1]["triggered_NF-303-2"]) is False
    assert list(df["threshold_NF-303-5"]) == [3, 3]


def test_missing_rules_and_fields_are_null_not_zero(tmp_path):
    _write_two_days(tmp_path)
    (tmp_path / "2026-11-29.json").write_text(
        json.dumps({"date": "2026-11-29", "dispatch": "sent"}), encoding="utf-8"
    )
    partial = {
        "dispatch": "sent",
        "triggered_rule_ids": ["NF-303-9"],
        "rules": [
            {"rule_id": "NF-303-1", "triggered": False},
            {"rule_id": "NF-303-9", "triggered": True, "consecutive_count": 0, "threshold": 1},
        ],
    }
    (tmp_path / "2026-11-30.json").write_text(json.dumps(partial), encoding="utf-8")

    df = load_ops_alerts_trend(str(tmp_path))

    assert list(df["date"]) == ["2026-11-29", "2026-11-30", "2026-12-01", "2026-12-02"]
    assert list(df.columns)[-3:] == ["triggered_NF-303-9", "count_NF-303-9", "threshold_NF-303-9"]
    no_rules = df.iloc[0]
    assert no_rules["dispatch"] == "sent"
    assert pd.isna(no_rules["triggered_rule_ids"])
    for column in rule_columns(list(DEFAULT_RULE_IDS) + ["NF-303-9"]):
        assert pd.isna(no_rules[column]), column
    part = df.iloc[1]
    assert bool(part["triggered_NF-303-1"]) is False
    assert pd.isna(part["count_NF-303-1"]) and pd.isna(part["threshold_NF-303-1"])
    assert pd.isna(part["triggered_NF-303-2"]) and pd.isna(part["count_NF-303-2"])
    assert part["count_NF-303-9"] == 0 and not pd.isna(part["count_NF-303-9"])
    # 12-01 の記録には NF-303-9 が無い
    assert pd.isna(df.iloc[2]["count_NF-303-9"])


def test_skips_non_date_names_and_broken_json(tmp_path):
    _write_two_days(tmp_path)
    (tmp_path / "2026-11-28.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "2026-11-27.json").write_text("[1, 2]", encoding="utf-8")
    (tmp_path / "latest.json").write_text(json.dumps({"dispatch": "sent"}), encoding="utf-8")
    (tmp_path / "2026-11-26.txt").write_text(json.dumps({"dispatch": "sent"}), encoding="utf-8")

    df = load_ops_alerts_trend(str(tmp_path))

    assert list(df["date"]) == ["2026-12-01", "2026-12-02"]


def test_warnings_come_from_own_logger_with_ops_alerts_label(tmp_path, caplog):
    # #3718: 壊れた記録の警告は drift_check_trend でなく、この module の logger と語で出る
    _write_two_days(tmp_path)
    (tmp_path / "2026-11-28.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "2026-11-29.json").write_text("[1, 2]", encoding="utf-8")
    (tmp_path / "notes.json").write_text(json.dumps({"dispatch": "sent"}), encoding="utf-8")
    name = "src.reporting.ops_alerts_trend"
    label = "運用アラートの記録"

    with caplog.at_level(logging.WARNING):
        df = load_ops_alerts_trend(str(tmp_path))

    assert list(df["date"]) == ["2026-12-01", "2026-12-02"]
    assert [r.name for r in caplog.records if r.levelno >= logging.WARNING] == [name] * 3
    messages = [r.getMessage() for r in caplog.records if r.name == name]
    assert messages[0].startswith(f"{label}を読めず飛ばす: {tmp_path / '2026-11-28.json'} (")
    assert messages[1] == f"{label}の形が違うため飛ばす: {tmp_path / '2026-11-29.json'}"
    assert messages[2] == f"{label}の名前の形が違うため飛ばす: {tmp_path / 'notes.json'}"


def test_markdown_and_csv_output(tmp_path):
    _write_two_days(tmp_path)
    (tmp_path / "2026-11-30.json").write_text(json.dumps({"dispatch": "sent"}), encoding="utf-8")
    df = load_ops_alerts_trend(str(tmp_path))

    csv_lines = format_ops_alerts_csv(df).splitlines()
    assert csv_lines[0].split(",")[: len(BASE_COLUMNS)] == BASE_COLUMNS
    assert csv_lines[1] == "2026-11-30,sent,null" + ",null" * (3 * len(DEFAULT_RULE_IDS))
    assert csv_lines[3].startswith("2026-12-02,failed,NF-303-1,True,3,3,False,1,3,")
    markdown = format_ops_alerts_markdown(df)
    assert "| 2026-11-30 | sent | null | null |" in markdown
    assert "| 2026-12-01 | not_sent |" in markdown

    empty = load_ops_alerts_trend(str(tmp_path / "missing"))
    assert format_ops_alerts_markdown(empty) == "データなし"


def test_cli_tail_and_csv(tmp_path, monkeypatch, capsys):
    import run_ops_alerts_trend as cli

    _write_two_days(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_ops_alerts_trend.py", "--dir", str(tmp_path)])
    cli.main()
    text = capsys.readouterr().out
    assert "| 2026-12-01 |" in text and "| 2026-12-02 |" in text

    out = tmp_path / "out" / "trend.csv"
    out.parent.mkdir()
    argv = ["run_ops_alerts_trend.py", "--dir", str(tmp_path), "--tail", "1"]
    argv += ["--format", "csv", "--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and lines[1].startswith("2026-12-02,failed,NF-303-1,")


def test_cli_empty_dir_prints_no_data(tmp_path, monkeypatch, capsys):
    import run_ops_alerts_trend as cli

    monkeypatch.setattr(sys, "argv", ["run_ops_alerts_trend.py", "--dir", str(tmp_path)])
    cli.main()
    assert capsys.readouterr().out == "データなし\n"
