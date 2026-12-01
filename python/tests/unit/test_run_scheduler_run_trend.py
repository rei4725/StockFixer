"""run_scheduler_run_trend.py（スケジューラーの実行の記録の表の CLI）の枝のテスト（#2399）。"""

import json
import sys

import pandas as pd
import pytest


def _events():
    """3回分の events。r1 は retry 1回の後に success、r2 は終わりの記録が無い、r3 は error。"""
    return [
        {
            "job_id": "daily",
            "period_key": "2026-11-02",
            "run_id": "r1",
            "status": "started",
            "reason": "schedule",
            "started_at": "2026-11-02T00:00:00+00:00",
        },
        {"job_id": "daily", "period_key": "2026-11-02", "status": "retry"},
        {
            "job_id": "daily",
            "period_key": "2026-11-02",
            "run_id": "r1",
            "status": "success",
            "finished_at": "2026-11-02T00:00:12+00:00",
            "duration_seconds": 12.5,
        },
        {
            "job_id": "weekly",
            "period_key": "2026-W45",
            "run_id": "r2",
            "status": "started",
            "reason": "schedule",
            "started_at": "2026-11-03T01:00:00+00:00",
        },
        {
            "job_id": "daily",
            "period_key": "2026-11-03",
            "run_id": "r3",
            "status": "started",
            "reason": "catchup",
            "started_at": "2026-11-03T00:00:00+00:00",
        },
        {
            "job_id": "daily",
            "period_key": "2026-11-03",
            "run_id": "r3",
            "status": "error",
            "finished_at": "2026-11-03T00:00:03+00:00",
            "duration_seconds": 3.0,
            "error": "boom",
        },
    ]


def _write_state(directory, name="state.json"):
    path = directory / name
    path.write_text(json.dumps({"events": _events()}), encoding="utf-8")
    return path


def _run(monkeypatch, *args):
    import run_scheduler_run_trend as cli

    monkeypatch.setattr(sys, "argv", ["run_scheduler_run_trend.py", *args])
    cli.main()


def _table_rows(lines):
    """Markdown の表の行を、見出しの列の名前で引ける dict の list にする。"""
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    return [dict(zip(header, (c.strip() for c in ln.strip("|").split("|")))) for ln in lines[2:]]


def test_default_prints_markdown_of_all_runs(tmp_path, monkeypatch, capsys):
    path = _write_state(tmp_path)
    _run(monkeypatch, "--path", str(path))
    out = capsys.readouterr().out
    lines = out.splitlines()

    assert out.endswith("\n")
    assert lines[0].startswith("| job_id | period_key | run_id | reason | status |")
    assert set(lines[1].replace("|", "").split()) == {"---"}
    rows = _table_rows(lines)
    assert [(r["run_id"], r["status"], r["missing_finish"]) for r in rows] == [
        ("r1", "success", "False"),
        ("r2", "null", "True"),
        ("r3", "error", "False"),
    ]
    assert rows[0]["retries"] == "1"
    assert rows[2]["error"] == "boom"


def test_default_path_reads_results_dir(tmp_path, monkeypatch, capsys):
    import run_scheduler_run_trend as cli

    _write_state(tmp_path, "scheduler_queue_state.json")
    monkeypatch.setattr(cli, "get_results_dir", lambda: str(tmp_path))
    _run(monkeypatch)
    rows = _table_rows(capsys.readouterr().out.splitlines())

    assert [r["run_id"] for r in rows] == ["r1", "r2", "r3"]


def test_job_filter_keeps_only_that_job(tmp_path, monkeypatch, capsys):
    path = _write_state(tmp_path)
    _run(monkeypatch, "--path", str(path), "--job", "daily")
    rows = _table_rows(capsys.readouterr().out.splitlines())

    assert [(r["job_id"], r["run_id"]) for r in rows] == [("daily", "r1"), ("daily", "r3")]


def test_since_filter_keeps_runs_started_on_or_after(tmp_path, monkeypatch, capsys):
    path = _write_state(tmp_path)
    _run(monkeypatch, "--path", str(path), "--since", "2026-11-03")
    rows = _table_rows(capsys.readouterr().out.splitlines())

    assert [r["run_id"] for r in rows] == ["r2", "r3"]


@pytest.mark.parametrize(
    "status, expected",
    [("unfinished", ["r2"]), ("error", ["r3"]), ("success", ["r1"])],
)
def test_status_filter(tmp_path, monkeypatch, capsys, status, expected):
    path = _write_state(tmp_path)
    _run(monkeypatch, "--path", str(path), "--status", status)
    rows = _table_rows(capsys.readouterr().out.splitlines())

    assert [r["run_id"] for r in rows] == expected


def test_filters_combine_and_no_rows_prints_no_data(tmp_path, monkeypatch, capsys):
    path = _write_state(tmp_path)
    _run(monkeypatch, "--path", str(path), "--job", "weekly", "--status", "error")

    assert capsys.readouterr().out == "データなし\n"


def test_csv_output_writes_file_not_stdout(tmp_path, monkeypatch, capsys):
    path = _write_state(tmp_path)
    out = tmp_path / "out.csv"
    _run(
        monkeypatch,
        *["--path", str(path), "--job", "daily", "--format", "csv", "--output", str(out)],
    )

    # --output を渡したときは標準出力に書かない
    assert capsys.readouterr().out == ""
    df = pd.read_csv(out, keep_default_na=False)
    assert list(df["run_id"]) == ["r1", "r3"]
    assert list(df["status"]) == ["success", "error"]
    assert list(df["retries"]) == [1, 0]
    assert list(df["duration_seconds"]) == pytest.approx([12.5, 3.0])
    # r1 の error は欠けで、CSV では null と書く
    assert list(df["error"]) == ["null", "boom"]


def test_csv_to_stdout(tmp_path, monkeypatch, capsys):
    path = _write_state(tmp_path)
    _run(monkeypatch, "--path", str(path), "--status", "unfinished", "--format", "csv")
    lines = capsys.readouterr().out.splitlines()

    assert lines[0].split(",")[:5] == ["job_id", "period_key", "run_id", "reason", "status"]
    assert len(lines) == 2
    assert lines[1].startswith("weekly,2026-W45,r2,schedule,null,")
