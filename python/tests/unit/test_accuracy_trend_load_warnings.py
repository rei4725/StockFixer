"""accuracy_trend.load_accuracy_reports の警告の文と読み方の単体テスト（#2666）。"""

import json
import logging

from src.reporting.accuracy_trend import load_accuracy_reports


def _write(path, payload) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_reads_in_name_order_and_fills_date_from_stem(tmp_path):
    _write(tmp_path / "2026-11-20.json", {"n_scored": 2})
    _write(tmp_path / "2026-11-19.json", {"n_scored": 1, "date": "2026-11-18"})

    reports = load_accuracy_reports(str(tmp_path))

    assert reports == [
        {"n_scored": 1, "date": "2026-11-18"},
        {"n_scored": 2, "date": "2026-11-20"},
    ]


def test_skips_broken_and_non_dict_json_with_same_warning_text(tmp_path, caplog):
    (tmp_path / "2026-11-17.json").write_text("{broken", encoding="utf-8")
    _write(tmp_path / "2026-11-18.json", [1, 2])
    _write(tmp_path / "2026-11-19.json", {"n_scored": 1})

    with caplog.at_level(logging.WARNING):
        reports = load_accuracy_reports(str(tmp_path))

    assert [r["date"] for r in reports] == ["2026-11-19"]
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(messages) == 2
    assert messages[0].startswith("採点の JSON を読めず飛ばす: ")
    assert "2026-11-17.json (" in messages[0]
    assert messages[0].endswith(")")
    assert messages[1].startswith("採点の JSON の形が違うため飛ばす: ")
    assert messages[1].endswith("2026-11-18.json")
