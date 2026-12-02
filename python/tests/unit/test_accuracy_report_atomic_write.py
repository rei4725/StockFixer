"""DailyAccuracyReport.write が NaN の日に前のファイルと置き場を汚さないことのテスト（#2481）。"""

import json
from datetime import date

import pytest

from src.prediction.accuracy_report import DailyAccuracyReport


def _report(output_dir, value):
    return DailyAccuracyReport(
        report_date=date(2026, 12, 2),
        output_dir=str(output_dir),
        sections={"unified": {"5": {"n_scored": 3, "hit_rate": value}}},
    )


def test_nan_raises_and_keeps_previous_file_without_temp(tmp_path):
    path = _report(tmp_path, 0.5).write(None)
    before = (tmp_path / "2026-12-02.json").read_text(encoding="utf-8")

    with pytest.raises(ValueError):
        _report(tmp_path, float("nan")).write(None)

    assert [p.name for p in tmp_path.iterdir()] == ["2026-12-02.json"]
    assert (tmp_path / "2026-12-02.json").read_text(encoding="utf-8") == before
    assert json.loads(before)["models"]["unified"]["5"]["hit_rate"] == 0.5
    assert path == str(tmp_path / "2026-12-02.json")


def test_writes_same_bytes_as_plain_json_dump(tmp_path):
    report = _report(tmp_path, 0.5)
    path = report.write(None)

    data = json.loads((tmp_path / "2026-12-02.json").read_text(encoding="utf-8"))
    assert (tmp_path / "2026-12-02.json").read_text(encoding="utf-8") == json.dumps(
        data, ensure_ascii=False, indent=2
    )
    assert data["models"] == {"unified": {"5": {"n_scored": 3, "hit_rate": 0.5}}}
    assert path.endswith("2026-12-02.json")
