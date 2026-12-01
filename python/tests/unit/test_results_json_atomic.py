"""results に週・日の JSON を書く3か所が壊さずに書くことのテスト（#2386）。"""

import json
from datetime import date, datetime

import pytest

from src.backtest.index_strategies_report import write_index_strategies_report
from src.orchestration.jobs.drift_record import DriftCheckRecord, write_drift_check_record
from src.trading.paper_weekly_backfill import write_week_file


def _boom(*_args, **_kwargs):
    raise RuntimeError("dump failed")


def _record(n_evaluated: int) -> DriftCheckRecord:
    return DriftCheckRecord(
        n_evaluated=n_evaluated,
        n_triggered=1,
        triggered_share=0.1,
        warn_share=0.3,
        warn=False,
        mae_threshold=0.05,
        hit_rate_threshold=0.45,
    )


def test_index_report_content_and_no_tmp_left(tmp_path):
    report = {"period": {"start": "1999-03-10"}, "名前": "指数", "rows": {"QQQ": 3}}

    path = write_index_strategies_report(report, date(2026, 12, 1), str(tmp_path))

    assert path == str(tmp_path / "2026-12-01.json")
    text = (tmp_path / "2026-12-01.json").read_text(encoding="utf-8")
    assert text == json.dumps({"as_of": "2026-12-01", **report}, ensure_ascii=False, indent=2)
    assert [p.name for p in tmp_path.iterdir()] == ["2026-12-01.json"]


def test_index_report_dump_failure_keeps_old_file(tmp_path, monkeypatch):
    write_index_strategies_report({"v": 1}, date(2026, 12, 1), str(tmp_path))
    monkeypatch.setattr(json, "dump", _boom)

    with pytest.raises(RuntimeError, match="dump failed"):
        write_index_strategies_report({"v": 2}, date(2026, 12, 1), str(tmp_path))

    monkeypatch.undo()
    assert [p.name for p in tmp_path.iterdir()] == ["2026-12-01.json"]
    saved = json.loads((tmp_path / "2026-12-01.json").read_text(encoding="utf-8"))
    assert saved == {"as_of": "2026-12-01", "v": 1}


def test_week_file_dump_failure_keeps_old_file(tmp_path, monkeypatch):
    write_week_file(str(tmp_path), {"week": "2026-W48", "markets": {"jp": {"v": 1}}})
    monkeypatch.setattr(json, "dump", _boom)

    with pytest.raises(RuntimeError, match="dump failed"):
        write_week_file(str(tmp_path), {"week": "2026-W48", "markets": {"jp": {"v": 2}}})

    monkeypatch.undo()
    assert [p.name for p in tmp_path.iterdir()] == ["2026-W48.json"]
    saved = json.loads((tmp_path / "2026-W48.json").read_text(encoding="utf-8"))
    assert saved == {"week": "2026-W48", "markets": {"jp": {"v": 1}}}


def test_drift_record_dump_failure_keeps_old_file_and_returns_none(tmp_path, monkeypatch):
    now = datetime(2026, 12, 1, 9, 0)
    assert write_drift_check_record(_record(10), out_dir=str(tmp_path), now=now) is not None
    monkeypatch.setattr(json, "dump", _boom)

    assert write_drift_check_record(_record(20), out_dir=str(tmp_path), now=now) is None

    monkeypatch.undo()
    assert [p.name for p in tmp_path.iterdir()] == ["2026-12-01.json"]
    saved = json.loads((tmp_path / "2026-12-01.json").read_text(encoding="utf-8"))
    assert saved["n_evaluated"] == 10
