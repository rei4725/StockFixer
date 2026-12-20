"""月報の予想の向きの節の2つの load が、自分の logger と記録の種類の語で警告するテスト（#3717）。"""

import json
import logging
from pathlib import Path

import pytest

from src.reporting.challenger_direction_trend import load_challenger_direction_trend
from src.reporting.prediction_invariants_trend import load_prediction_invariants_trend


def _write(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _fill_dated_dir(directory: Path) -> None:
    _write(directory / "2026-01-03.json", {"v": 3})
    _write(directory / "2026-01-01.json", {"v": 1})
    _write(directory / "notes.json", {"v": 0})
    (directory / "2026-01-02.json").write_text("{broken", encoding="utf-8")
    _write(directory / "2026-01-04.json", [1, 2])
    _write(directory / "2026-01-05.txt", {"v": 5})


@pytest.mark.parametrize(
    ("loader", "name", "label"),
    [
        (
            load_prediction_invariants_trend,
            "src.reporting.prediction_invariants_trend",
            "予想の向きの記録",
        ),
        (
            load_challenger_direction_trend,
            "src.reporting.challenger_direction_trend",
            "Challenger の予想の向きの記録",
        ),
    ],
)
def test_load_warns_from_own_logger_with_own_label(tmp_path, caplog, loader, name, label):
    _fill_dated_dir(tmp_path)

    with caplog.at_level(logging.WARNING):
        df = loader(str(tmp_path))

    assert list(df["date"]) == ["2026-01-01", "2026-01-03"]
    messages = [r.getMessage() for r in caplog.records if r.name == name]
    assert len(messages) == 3
    assert messages[0].startswith(f"{label}を読めず飛ばす: {tmp_path / '2026-01-02.json'} (")
    assert messages[1] == f"{label}の形が違うため飛ばす: {tmp_path / '2026-01-04.json'}"
    assert messages[2] == f"{label}の名前の形が違うため飛ばす: {tmp_path / 'notes.json'}"
    others = [r for r in caplog.records if r.name == "src.reporting.drift_check_trend"]
    assert others == []
