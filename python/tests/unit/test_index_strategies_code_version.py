"""指数の流れの戦略の長い測りのコードの版（#3930）。結果のファイルは tmp_path に書く。"""

import json
import logging
from dataclasses import asdict
from datetime import date

import pytest

from src.backtest.index_strategies_report import (
    HISTORY_START,
    REQUIRED_REPORT_KEYS,
    IndexStrategyParams,
    is_report_fresh,
)
from src.reporting.index_strategies_summary import build_index_strategies_runs_table

_TODAY = date(2026, 12, 5)
_FILE = "2026-11-28.json"


def _cv():
    from src.backtest import index_strategies_code_version

    return index_strategies_code_version


def _content(**extra) -> dict:
    """30日以内・鍵がそろい・params と period が今と同じ結果のファイルの中身。"""
    content: dict = {key: {} for key in REQUIRED_REPORT_KEYS}
    content["params"] = asdict(IndexStrategyParams())
    content["period"] = {"requested_start": HISTORY_START}
    content.update(extra)
    return content


def _fresh(tmp_path, content: dict) -> bool:
    (tmp_path / _FILE).write_text(json.dumps(content), encoding="utf-8")
    return is_report_fresh(
        str(tmp_path), _TODAY, params=IndexStrategyParams(), requested_start=HISTORY_START
    )


def test_version_is_12_hex_and_stable():
    cv = _cv()
    version = cv.index_strategies_code_version()
    assert len(version) == 12
    int(version, 16)
    assert cv.index_strategies_code_version() == version


def test_scope_covers_calculation_modules():
    cv = _cv()
    assert set(cv.INDEX_STRATEGIES_CODE_SCOPE) >= {
        "src/backtest/index_strategies.py",
        "src/backtest/index_strategies_stop.py",
        "src/backtest/index_strategies_report.py",
    }


def test_version_changes_when_scope_file_changes(tmp_path, monkeypatch):
    cv = _cv()
    target = tmp_path / "src" / "a.py"
    target.parent.mkdir()
    target.write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(cv, "_PYTHON_DIR", tmp_path)
    monkeypatch.setattr(cv, "INDEX_STRATEGIES_CODE_SCOPE", ("src/a.py",))
    before = cv.index_strategies_code_version()
    target.write_text("x = 2\n", encoding="utf-8")
    after = cv.index_strategies_code_version()
    assert after != before
    # 改行の違いでは変わらない
    target.write_bytes(b"x = 2\r\n")
    assert cv.index_strategies_code_version() == after


def test_version_is_unknown_when_scope_file_is_missing(tmp_path, monkeypatch):
    cv = _cv()
    monkeypatch.setattr(cv, "_PYTHON_DIR", tmp_path)
    monkeypatch.setattr(cv, "INDEX_STRATEGIES_CODE_SCOPE", ("src/none.py",))
    assert cv.index_strategies_code_version() == cv.UNKNOWN_VERSION


def test_fresh_when_code_version_matches(tmp_path):
    cv = _cv()
    content = _content(code_version=cv.index_strategies_code_version())
    assert _fresh(tmp_path, content)


def test_not_fresh_when_code_version_differs(tmp_path, caplog):
    with caplog.at_level(logging.INFO):
        assert not _fresh(tmp_path, _content(code_version="000000000000"))
    assert "000000000000" in caplog.text


def test_not_fresh_when_code_version_is_missing(tmp_path):
    assert not _fresh(tmp_path, _content())


@pytest.mark.parametrize("value", [None, 1, ["x"]])
def test_not_fresh_when_code_version_is_not_text(tmp_path, value):
    assert not _fresh(tmp_path, _content(code_version=value))


def test_not_fresh_when_current_version_is_unknown(tmp_path, monkeypatch):
    cv = _cv()
    import src.backtest.index_strategies_report as report_module

    monkeypatch.setattr(report_module, "index_strategies_code_version", lambda: cv.UNKNOWN_VERSION)
    assert not _fresh(tmp_path, _content(code_version=cv.UNKNOWN_VERSION))


def test_runs_table_has_code_version_column_blank_for_old_files():
    stats = {"cagr": 0.1, "max_drawdown": 0.3, "max_recovery_days": 10, "calmar": 0.3}
    old = {"period": {}, "params": {}, "strategies": {"regime": stats}}
    new = {**old, "code_version": "abcdef012345"}

    df = build_index_strategies_runs_table([("2026-12-05", old), ("2026-12-12", new)])

    assert "code_version" in df.columns
    assert df.loc[0, "code_version"] is None
    assert df.loc[1, "code_version"] == "abcdef012345"
