"""reporting/pre_close_alerts_trend.py と run_pre_close_alerts_trend.py のテスト（#2963）。"""

import json
import logging
import sys

from src.reporting.pre_close_alerts_trend import (
    BASE_COLUMNS,
    COUNT_COLUMNS,
    TAIL_COLUMNS,
    format_pre_close_alerts_csv,
    format_pre_close_alerts_markdown,
    load_pre_close_alerts_trend,
    tail_days,
)


def _pos(symbol: str, alert_type: str) -> dict:
    return {"symbol": symbol, "alert_type": alert_type, "qty": 100}


def _write(tmp_path, name: str, payload: dict) -> None:
    (tmp_path / name).write_text(json.dumps(payload), encoding="utf-8")


def _write_days(tmp_path) -> None:
    # 評価した日
    _write(
        tmp_path,
        "2026-12-08.json",
        {
            "date": "2026-12-08",
            "recorded_at": "2026-12-08T06:00:00Z",
            "predicted_at": "2026-12-08T05:30:00Z",
            "skip_reason": None,
            "n_positions": 4,
            "counts": {"take_profit": 1, "stop_loss": 2, "hold": 1, "no_prediction": 0},
            "positions": [
                _pos("7203.T", "stop_loss"),
                _pos("6758.T", "take_profit"),
                _pos("9984.T", "stop_loss"),
                _pos("8306.T", "hold"),
            ],
        },
    )
    # 保有0件の日
    _write(
        tmp_path,
        "2026-12-09.json",
        {
            "date": "2026-12-09",
            "recorded_at": "2026-12-09T06:00:00Z",
            "predicted_at": "2026-12-09T05:30:00Z",
            "skip_reason": "no_positions",
            "n_positions": 0,
            "counts": {"take_profit": 0, "stop_loss": 0, "hold": 0, "no_prediction": 0},
            "positions": [],
        },
    )
    # 評価しなかった日
    _write(
        tmp_path,
        "2026-12-10.json",
        {
            "date": "2026-12-10",
            "recorded_at": "2026-12-10T06:00:00Z",
            "predicted_at": None,
            "skip_reason": "no_predictions",
            "n_positions": None,
            "counts": None,
            "positions": None,
        },
    )


def test_evaluated_day_has_counts_and_symbols(tmp_path):
    _write_days(tmp_path)
    df = load_pre_close_alerts_trend(str(tmp_path))

    assert list(df.columns) == BASE_COLUMNS + COUNT_COLUMNS + TAIL_COLUMNS
    assert list(df["date"]) == ["2026-12-08", "2026-12-09", "2026-12-10"]
    row = df.iloc[0]
    assert row["predicted_at"] == "2026-12-08T05:30:00Z"
    assert row["n_positions"] == 4
    assert row["count_take_profit"] == 1
    assert row["count_stop_loss"] == 2
    assert row["count_hold"] == 1
    assert row["count_no_prediction"] == 0
    assert row["stop_loss_symbols"] == "7203.T 9984.T"
    assert row["take_profit_symbols"] == "6758.T"


def test_no_positions_day_is_zero_and_empty(tmp_path):
    _write_days(tmp_path)
    row = load_pre_close_alerts_trend(str(tmp_path)).iloc[1]

    assert row["skip_reason"] == "no_positions"
    assert row["n_positions"] == 0
    for column in COUNT_COLUMNS:
        assert row[column] == 0, column
    assert row["stop_loss_symbols"] == ""
    assert row["take_profit_symbols"] == ""


def test_not_evaluated_day_is_null_not_zero(tmp_path):
    _write_days(tmp_path)
    df = load_pre_close_alerts_trend(str(tmp_path))
    row = df.iloc[2]

    assert row["skip_reason"] == "no_predictions"
    for column in ["predicted_at", "n_positions"] + COUNT_COLUMNS + TAIL_COLUMNS:
        assert df[column].isna().iloc[2], column

    csv_lines = format_pre_close_alerts_csv(df).splitlines()
    assert csv_lines[3] == "2026-12-10,null,no_predictions,null,null,null,null,null,null,null"


def test_unknown_type_becomes_extra_column_and_bad_value_is_null(tmp_path):
    _write(
        tmp_path,
        "2026-12-08.json",
        {
            "date": "2026-12-08",
            "skip_reason": None,
            "n_positions": "3",
            "counts": {"take_profit": 1.5, "trim": 2},
            "positions": "broken",
        },
    )
    df = load_pre_close_alerts_trend(str(tmp_path))

    assert list(df.columns) == BASE_COLUMNS + COUNT_COLUMNS + ["count_trim"] + TAIL_COLUMNS
    row = df.iloc[0]
    assert df["n_positions"].isna().iloc[0]
    assert df["count_take_profit"].isna().iloc[0]
    assert df["count_stop_loss"].isna().iloc[0]
    assert row["count_trim"] == 2
    assert df["stop_loss_symbols"].isna().iloc[0]


def test_skips_bad_names_and_broken_json_with_warning(tmp_path, caplog):
    _write_days(tmp_path)
    (tmp_path / "2026-12-07.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "2026-12-06.json").write_text("[1, 2]", encoding="utf-8")
    (tmp_path / "2026-12-05_090500_000000.json").write_text("{}", encoding="utf-8")
    (tmp_path / "latest.json").write_text("{}", encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        df = load_pre_close_alerts_trend(str(tmp_path))

    assert list(df["date"]) == ["2026-12-08", "2026-12-09", "2026-12-10"]
    warned = " ".join(r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)
    for name in [
        "2026-12-07.json",
        "2026-12-06.json",
        "2026-12-05_090500_000000.json",
        "latest.json",
    ]:
        assert name in warned, name


def test_missing_dir_is_empty_table(tmp_path):
    empty = load_pre_close_alerts_trend(str(tmp_path / "missing"))
    assert empty.empty
    assert list(empty.columns) == BASE_COLUMNS + COUNT_COLUMNS + TAIL_COLUMNS
    assert format_pre_close_alerts_markdown(empty) == "データなし"
    assert tail_days(empty, 3).empty


def test_markdown_and_csv_output(tmp_path):
    _write_days(tmp_path)
    df = load_pre_close_alerts_trend(str(tmp_path))

    csv_lines = format_pre_close_alerts_csv(df).splitlines()
    assert csv_lines[0].split(",") == [
        "date",
        "predicted_at",
        "skip_reason",
        "n_positions",
        "count_take_profit",
        "count_stop_loss",
        "count_hold",
        "count_no_prediction",
        "stop_loss_symbols",
        "take_profit_symbols",
    ]
    assert csv_lines[1] == "2026-12-08,2026-12-08T05:30:00Z,null,4,1,2,1,0,7203.T 9984.T,6758.T"
    markdown = format_pre_close_alerts_markdown(df)
    assert "| 2026-12-09 | 2026-12-09T05:30:00Z | no_positions | 0 | 0 | 0 | 0 | 0 |" in markdown
    assert "| 2026-12-10 | null | no_predictions | null | null |" in markdown


def test_cli_markdown_csv_and_tail(tmp_path, monkeypatch, capsys):
    import run_pre_close_alerts_trend as cli

    _write_days(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_pre_close_alerts_trend.py", "--dir", str(tmp_path)])
    cli.main()
    text = capsys.readouterr().out
    for date in ["2026-12-08", "2026-12-09", "2026-12-10"]:
        assert f"| {date} |" in text

    out = tmp_path / "out" / "trend.csv"
    out.parent.mkdir()
    argv = ["run_pre_close_alerts_trend.py", "--dir", str(tmp_path), "--tail", "1"]
    argv += ["--format", "csv", "--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and lines[1].startswith("2026-12-10,")

    argv = ["run_pre_close_alerts_trend.py", "--dir", str(tmp_path), "--tail", "2"]
    argv += ["--format", "csv"]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3 and lines[1].startswith("2026-12-09,")


def test_cli_empty_dir_prints_no_data(tmp_path, monkeypatch, capsys):
    import run_pre_close_alerts_trend as cli

    monkeypatch.setattr(sys, "argv", ["run_pre_close_alerts_trend.py", "--dir", str(tmp_path)])
    cli.main()
    assert capsys.readouterr().out == "データなし\n"
