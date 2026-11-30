"""order_gate_trend.read_order_records の単体テスト（#2371）。"""

import json
import logging

from src.reporting.order_gate_trend import read_order_records


def _write(path, payload) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_reads_in_name_order_and_fills_date_from_stem(tmp_path):
    _write(tmp_path / "2026-11-20.json", {"buy_orders": 2})
    _write(tmp_path / "2026-11-19.json", {"buy_orders": 1})

    records = read_order_records(str(tmp_path))

    assert records == [
        {"buy_orders": 1, "date": "2026-11-19"},
        {"buy_orders": 2, "date": "2026-11-20"},
    ]


def test_does_not_overwrite_existing_date_and_adds_no_route(tmp_path):
    _write(tmp_path / "2026-11-19.json", {"date": "2026-11-18"})

    records = read_order_records(str(tmp_path))

    assert records == [{"date": "2026-11-18"}]


def test_skips_broken_and_non_dict_json_with_warning(tmp_path, caplog):
    (tmp_path / "2026-11-17.json").write_text("{broken", encoding="utf-8")
    _write(tmp_path / "2026-11-18.json", [1, 2])
    _write(tmp_path / "2026-11-19.json", {"buy_orders": 1})

    with caplog.at_level(logging.WARNING):
        records = read_order_records(str(tmp_path))

    assert [r["date"] for r in records] == ["2026-11-19"]
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    messages = [r.getMessage() for r in warnings]
    assert len(warnings) == 2
    assert messages[0].startswith("発注の記録の JSON を読めず飛ばす: ")
    assert "2026-11-17.json (" in messages[0]
    assert messages[1].startswith("発注の記録の JSON の形が違うため飛ばす: ")
    assert messages[1].endswith("2026-11-18.json")


def test_label_goes_into_warning_text(tmp_path, caplog):
    (tmp_path / "2026-11-17.json").write_text("{broken", encoding="utf-8")
    _write(tmp_path / "2026-11-18.json", "text")

    with caplog.at_level(logging.WARNING):
        records = read_order_records(str(tmp_path), label="ルールの道の記録")

    assert records == []
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert messages[0].startswith("ルールの道の記録の JSON を読めず飛ばす: ")
    assert messages[1].startswith("ルールの道の記録の JSON の形が違うため飛ばす: ")


def test_missing_dir_returns_empty(tmp_path):
    assert read_order_records(str(tmp_path / "none")) == []
