"""月報の「週の最適化の回」の節の、記録の欠けた回の枝のテスト（#3675）

開始の時刻（started_at）が無い・読めない回、終わった回の totals の欠け、
その日の最後の回の backlog の欠けを、optimize_run_lines を直に呼んで確かめる。
"""

from __future__ import annotations

import json

from src.reporting.monthly_optimize_runs import optimize_run_lines

_SECTION = "## 週の最適化の回"
_HEADER = (
    "| date_jst | started | finished | unfinished | success | failed"
    " | cgroup_peak_ratio_max | remaining_jp | remaining_us |"
)
_SEPARATOR = "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"
_NO_DATA = [_SECTION, "", "データなし", ""]


def _write_named(record_dir, name: str, data: dict) -> None:
    """名前の時刻（YYYYMMDDTHHMMSSZ）を指定して、中身をそのまま書く。"""
    record_dir.mkdir(parents=True, exist_ok=True)
    (record_dir / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")


def _write(record_dir, started_at: str, **fields) -> None:
    name = started_at.replace("-", "").replace(":", "")
    _write_named(record_dir, name, {"started_at": started_at, "finished_at": None, **fields})


def _backlog(jp: int, us: int) -> dict:
    return {
        "jp": {"remaining": jp, "oldest_optimized": None},
        "us": {"remaining": us, "oldest_optimized": None},
    }


def _write_unreadable_starts(record_dir) -> None:
    """名前の時刻は 12 月だが、started_at が無い・null・読めない回を書く。"""
    finished = {
        "finished_at": "2026-12-08T02:00:00Z",
        "totals": {"success": 7, "skipped": 0, "failed": 3},
        "backlog": _backlog(11, 22),
    }
    _write_named(record_dir, "20261208T010000Z", {**finished})
    _write_named(record_dir, "20261208T020000Z", {"started_at": None, **finished})
    _write_named(record_dir, "20261208T030000Z", {"started_at": "not-a-time", **finished})


def test_month_with_only_unreadable_started_at_is_no_data(tmp_path):
    record_dir = tmp_path / "optimize_runs"
    _write_unreadable_starts(record_dir)

    assert optimize_run_lines(str(record_dir), "2026-12") == _NO_DATA


def test_unreadable_started_at_is_not_counted_with_readable_runs(tmp_path):
    record_dir = tmp_path / "optimize_runs"
    _write_unreadable_starts(record_dir)
    _write(
        record_dir,
        "2026-12-08T04:00:00Z",
        finished_at="2026-12-08T05:00:00Z",
        totals={"success": 20, "skipped": 0, "failed": 1},
        backlog=_backlog(90, 40),
    )

    lines = optimize_run_lines(str(record_dir), "2026-12")

    # 読めない回の success 7・failed 3・backlog 11・22 は入らない
    assert lines == [
        _SECTION,
        "",
        _HEADER,
        _SEPARATOR,
        "| 2026-12-08 | 1 | 1 | 0 | 20 | 1 | null | 90 | 40 |",
        "",
        "月の合計: 始まった回 1、終わった回 1、途中で消えた回 0",
        "",
    ]


def test_finished_run_without_totals_counts_as_finished_with_null_totals(tmp_path):
    record_dir = tmp_path / "optimize_runs"
    _write(record_dir, "2026-12-08T01:00:00Z", finished_at="2026-12-08T02:00:00Z")

    lines = optimize_run_lines(str(record_dir), "2026-12")

    assert lines[4] == "| 2026-12-08 | 1 | 1 | 0 | null | null | null | null | null |"
    assert lines[6] == "月の合計: 始まった回 1、終わった回 1、途中で消えた回 0"


def test_finished_run_missing_totals_is_left_out_of_day_total(tmp_path):
    record_dir = tmp_path / "optimize_runs"
    _write(
        record_dir,
        "2026-12-08T01:00:00Z",
        finished_at="2026-12-08T02:00:00Z",
        totals={"success": 20, "skipped": 0, "failed": 1},
    )
    _write(record_dir, "2026-12-08T03:00:00Z", finished_at="2026-12-08T04:00:00Z")
    _write(
        record_dir,
        "2026-12-08T05:00:00Z",
        finished_at="2026-12-08T06:00:00Z",
        totals={"success": 4},
    )

    lines = optimize_run_lines(str(record_dir), "2026-12")

    # success は 20+4、failed は 1 だけ（欠けた回を合計から外す）。終わった回は3回とも数える
    assert lines[4] == "| 2026-12-08 | 3 | 3 | 0 | 24 | 1 | null | null | null |"
    assert lines[6] == "月の合計: 始まった回 3、終わった回 3、途中で消えた回 0"


def test_unfinished_run_totals_are_not_summed(tmp_path):
    record_dir = tmp_path / "optimize_runs"
    _write(
        record_dir,
        "2026-12-08T01:00:00Z",
        finished_at="2026-12-08T02:00:00Z",
        totals={"success": 20, "skipped": 0, "failed": 1},
    )
    _write(
        record_dir,
        "2026-12-08T03:00:00Z",
        totals={"success": 100, "skipped": 0, "failed": 50},
    )

    lines = optimize_run_lines(str(record_dir), "2026-12")

    assert lines[4] == "| 2026-12-08 | 2 | 1 | 1 | 20 | 1 | null | null | null |"


def test_remaining_is_null_when_last_run_of_day_has_no_backlog(tmp_path):
    record_dir = tmp_path / "optimize_runs"
    _write(
        record_dir,
        "2026-12-08T01:00:00Z",
        finished_at="2026-12-08T02:00:00Z",
        totals={"success": 20, "skipped": 0, "failed": 1},
        backlog=_backlog(90, 40),
    )
    _write(record_dir, "2026-12-08T03:00:00Z")

    lines = optimize_run_lines(str(record_dir), "2026-12")

    # 前の回の backlog 90・40 に戻らず、最後の回の欠けで null になる
    assert lines[4] == "| 2026-12-08 | 2 | 1 | 1 | 20 | 1 | null | null | null |"


def test_remaining_is_null_only_for_market_missing_in_last_run(tmp_path):
    record_dir = tmp_path / "optimize_runs"
    _write(record_dir, "2026-12-08T01:00:00Z", backlog=_backlog(90, 40))
    _write(
        record_dir,
        "2026-12-08T03:00:00Z",
        backlog={"jp": {"remaining": 80, "oldest_optimized": None}, "us": None},
    )

    lines = optimize_run_lines(str(record_dir), "2026-12")

    assert lines[4] == "| 2026-12-08 | 2 | 0 | 2 | null | null | null | 80 | null |"


def test_remaining_comes_from_last_started_run_per_day(tmp_path):
    record_dir = tmp_path / "optimize_runs"
    _write(record_dir, "2026-12-08T03:00:00Z", backlog=_backlog(70, 30))
    _write(record_dir, "2026-12-08T01:00:00Z", backlog=_backlog(90, 40))
    _write(record_dir, "2026-12-09T01:00:00Z")

    lines = optimize_run_lines(str(record_dir), "2026-12")

    assert lines[4] == "| 2026-12-08 | 2 | 0 | 2 | null | null | null | 70 | 30 |"
    assert lines[5] == "| 2026-12-09 | 1 | 0 | 1 | null | null | null | null | null |"
