"""reporting/weekly_review_trend.py と run_weekly_review_trend.py のテスト（#2983）。"""

import json
import logging
import sys

from src.reporting.weekly_review_trend import (
    COLUMNS,
    find_week,
    format_week_text,
    format_weekly_review_csv,
    format_weekly_review_markdown,
    load_weekly_review_trend,
    read_weekly_review_files,
    tail_weeks,
)

REVIEW_1201 = "懸念点: 精度が下がった。\n推奨アクション: 閾値を見直す。"
DIGEST_1201 = "horizon=5\n方向一致率 52.0%"


def _write(tmp_path, name: str, payload: dict) -> None:
    (tmp_path / name).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _write_weeks(tmp_path) -> None:
    # 名前の順に読むことを確かめるため、書く順を週の順と変える
    _write(
        tmp_path,
        "2026-12-08.json",
        {
            "week_start": "2026-12-08",
            "recorded_at": "2026-12-13T01:00:00Z",
            "model": "claude-x",
            "review": None,
            "digest": None,
        },
    )
    _write(
        tmp_path,
        "2026-12-01.json",
        {
            "week_start": "2026-12-01",
            "recorded_at": "2026-12-06T01:00:00Z",
            "model": "claude-x",
            "review": REVIEW_1201,
            "digest": DIGEST_1201,
        },
    )
    _write(
        tmp_path,
        "2026-11-24.json",
        {
            "week_start": "2026-11-24",
            "recorded_at": "2026-11-29T01:00:00Z",
            "model": "claude-x",
            "review": None,
            "digest": "horizon=5",
        },
    )


def test_weeks_are_in_order_with_lengths(tmp_path):
    _write_weeks(tmp_path)
    df = load_weekly_review_trend(str(tmp_path))

    assert list(df.columns) == COLUMNS
    assert list(df["week_start"]) == ["2026-11-24", "2026-12-01", "2026-12-08"]
    row = df.iloc[1]
    assert row["recorded_at"] == "2026-12-06T01:00:00Z"
    assert row["model"] == "claude-x"
    assert bool(row["has_review"]) is True
    assert row["review_chars"] == len(REVIEW_1201)
    assert row["digest_chars"] == len(DIGEST_1201)


def test_null_review_week_is_false_and_null_length(tmp_path):
    _write_weeks(tmp_path)
    df = load_weekly_review_trend(str(tmp_path))

    assert bool(df.iloc[0]["has_review"]) is False
    assert df["review_chars"].isna().iloc[0]
    assert df.iloc[0]["digest_chars"] == len("horizon=5")
    assert bool(df.iloc[2]["has_review"]) is False
    assert df["review_chars"].isna().iloc[2]
    assert df["digest_chars"].isna().iloc[2]

    csv_lines = format_weekly_review_csv(df).splitlines()
    assert csv_lines[3] == "2026-12-08,2026-12-13T01:00:00Z,claude-x,False,null,null"


def test_empty_or_non_text_review_is_not_counted_as_review(tmp_path):
    _write(tmp_path, "2026-12-01.json", {"review": "", "digest": 3, "model": 1})
    df = load_weekly_review_trend(str(tmp_path))

    row = df.iloc[0]
    assert bool(row["has_review"]) is False
    assert row["review_chars"] == 0
    assert df["digest_chars"].isna().iloc[0]
    assert df["model"].isna().iloc[0]
    assert df["recorded_at"].isna().iloc[0]


def test_skips_bad_names_and_broken_json_with_warning(tmp_path, caplog):
    _write_weeks(tmp_path)
    (tmp_path / "2026-11-17.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "2026-11-10.json").write_text('["a"]', encoding="utf-8")
    (tmp_path / "latest.json").write_text("{}", encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        df = load_weekly_review_trend(str(tmp_path))

    assert list(df["week_start"]) == ["2026-11-24", "2026-12-01", "2026-12-08"]
    warned = " ".join(r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)
    for name in ["2026-11-17.json", "2026-11-10.json", "latest.json"]:
        assert name in warned, name


def test_read_files_in_week_order_with_module_warnings(tmp_path, caplog):
    # 名前の形の写しを json_reports に寄せても、値と警告の文が変わらない（#3737）
    _write_weeks(tmp_path)
    (tmp_path / "2026-11-17.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "2026-11-10.json").write_text('["a"]', encoding="utf-8")
    (tmp_path / "latest.json").write_text("{}", encoding="utf-8")

    module = "src.reporting.weekly_review_trend"
    with caplog.at_level(logging.WARNING, logger=module):
        records = read_weekly_review_files(str(tmp_path))

    assert [d for d, _ in records] == ["2026-11-24", "2026-12-01", "2026-12-08"]
    assert records[1][1]["review"] == REVIEW_1201
    warned = [
        r.getMessage() for r in caplog.records if r.name == module and r.levelno == logging.WARNING
    ]
    assert len(warned) == 3
    assert any(m.startswith("週の講評の記録を読めず飛ばす: ") for m in warned)
    assert any(m.startswith("週の講評の記録の形が違うため飛ばす: ") for m in warned)
    assert any(m.startswith("週の講評の記録の名前の形が違うため飛ばす: ") for m in warned)


def test_missing_dir_is_empty_table(tmp_path):
    empty = load_weekly_review_trend(str(tmp_path / "missing"))
    assert empty.empty
    assert list(empty.columns) == COLUMNS
    assert format_weekly_review_markdown(empty) == "データなし"
    assert tail_weeks(empty, 2).empty


def test_markdown_output_and_tail(tmp_path):
    _write_weeks(tmp_path)
    df = load_weekly_review_trend(str(tmp_path))

    markdown = format_weekly_review_markdown(df)
    assert "| 2026-11-24 | 2026-11-29T01:00:00Z | claude-x | False | null | 9 |" in markdown
    assert list(tail_weeks(df, 2)["week_start"]) == ["2026-12-01", "2026-12-08"]
    assert tail_weeks(df, 0).empty


def test_find_week_and_text(tmp_path):
    _write_weeks(tmp_path)
    records = read_weekly_review_files(str(tmp_path))

    data = find_week(records, "2026-12-01")
    assert data is not None
    text = format_week_text("2026-12-01", data)
    assert REVIEW_1201 in text
    assert DIGEST_1201 in text
    assert find_week(records, "2026-01-05") is None

    null_text = format_week_text("2026-12-08", find_week(records, "2026-12-08") or {})
    assert "## review\nnull\n" in null_text
    assert null_text.endswith("## digest\nnull\n")


def test_cli_table_csv_and_tail(tmp_path, monkeypatch, capsys):
    import run_weekly_review_trend as cli

    _write_weeks(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_weekly_review_trend.py", "--dir", str(tmp_path)])
    cli.main()
    text = capsys.readouterr().out
    for week in ["2026-11-24", "2026-12-01", "2026-12-08"]:
        assert f"| {week} |" in text

    out = tmp_path / "out" / "trend.csv"
    out.parent.mkdir()
    argv = ["run_weekly_review_trend.py", "--dir", str(tmp_path), "--tail", "1"]
    argv += ["--format", "csv", "--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and lines[1].startswith("2026-12-08,")


def test_cli_week_prints_review_and_digest_as_is(tmp_path, monkeypatch, capsys):
    import run_weekly_review_trend as cli

    _write_weeks(tmp_path)
    argv = ["run_weekly_review_trend.py", "--dir", str(tmp_path), "--week", "2026-12-01"]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    text = capsys.readouterr().out
    assert text == (
        "# week_start: 2026-12-01\n"
        "- recorded_at: 2026-12-06T01:00:00Z\n"
        "- model: claude-x\n"
        "\n## review\n" + REVIEW_1201 + "\n"
        "\n## digest\n" + DIGEST_1201 + "\n"
    )


def test_cli_week_missing_prints_no_record(tmp_path, monkeypatch, capsys):
    import run_weekly_review_trend as cli

    _write_weeks(tmp_path)
    argv = ["run_weekly_review_trend.py", "--dir", str(tmp_path), "--week", "2026-01-05"]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    assert capsys.readouterr().out == "記録なし: 2026-01-05\n"


def test_cli_empty_dir_prints_no_data(tmp_path, monkeypatch, capsys):
    import run_weekly_review_trend as cli

    monkeypatch.setattr(sys, "argv", ["run_weekly_review_trend.py", "--dir", str(tmp_path)])
    cli.main()
    assert capsys.readouterr().out == "データなし\n"
