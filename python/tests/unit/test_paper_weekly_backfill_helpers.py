"""紙の週の成績の見直しの部品を直に呼ぶテスト（#3653）。

_read_week_file・_keep_drawdown_values・_fill_week_benchmark_drawdown の各枝を、
tmp_path の週のファイルで確かめる。期待値は今のコードを読んで出した。
"""

from __future__ import annotations

import copy
import json
import logging
from datetime import date, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from src.trading.paper_weekly_backfill import (
    _fill_week_benchmark_drawdown,
    _keep_drawdown_values,
    _read_week_file,
)

_LOGGER = "src.trading.paper_weekly_backfill"
_WEEK = "2026-W50"
_WEEK_END = date(2026, 12, 11)


def _write(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def _jp(
    mdd: float | None = -0.1,
    bench_mdd: float | None = -0.05,
    **extra: Any,
) -> dict[str, Any]:
    values: dict[str, Any] = {
        "excess_return": 0.01,
        "max_drawdown": mdd,
        "annualized_return": None if mdd is None else 0.2,
        "calmar": None if mdd is None else 2.0,
        "benchmark_max_drawdown": bench_mdd,
        "benchmark_annualized_return": None if bench_mdd is None else 0.1,
        "benchmark_calmar": None if bench_mdd is None else 2.0,
    }
    values.update(extra)
    return values


# --- _read_week_file -------------------------------------------------------


def test_read_week_file_missing_returns_none(tmp_path: Path, caplog: Any) -> None:
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        assert _read_week_file(str(tmp_path / "none.json")) is None
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_read_week_file_broken_json_warns(tmp_path: Path, caplog: Any) -> None:
    path = tmp_path / "w.json"
    path.write_text('{"week": ', encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        assert _read_week_file(str(path)) is None
    assert any("読めない" in r.getMessage() for r in caplog.records)


def test_read_week_file_not_dict_warns(tmp_path: Path, caplog: Any) -> None:
    path = tmp_path / "w.json"
    _write(path, [1, 2])
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        assert _read_week_file(str(path)) is None
    assert any("形が違う" in r.getMessage() for r in caplog.records)


def test_read_week_file_markets_list_warns(tmp_path: Path, caplog: Any) -> None:
    path = tmp_path / "w.json"
    _write(path, {"markets": []})
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        assert _read_week_file(str(path)) is None
    assert any("形が違う" in r.getMessage() for r in caplog.records)


def test_read_week_file_empty_markets_returns_none(tmp_path: Path, caplog: Any) -> None:
    path = tmp_path / "w.json"
    _write(path, {"markets": {}})
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        assert _read_week_file(str(path)) is None
    # 空の markets は形の違いではないので知らせない
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_read_week_file_returns_content(tmp_path: Path) -> None:
    path = tmp_path / "w.json"
    data = {"week": _WEEK, "markets": {"jp": {"excess_return": 0.01}}}
    _write(path, data)
    assert _read_week_file(str(path)) == data


# --- _keep_drawdown_values -------------------------------------------------


def _result(markets: dict[str, Any]) -> dict[str, Any]:
    return {"week": _WEEK, "markets": markets}


def test_keep_account_only_when_account_null() -> None:
    current = _result({"jp": _jp(-0.1, -0.05)})
    new_jp = _jp(None, -0.07)
    kept = _keep_drawdown_values(current, _result({"jp": new_jp}))
    jp = kept["markets"]["jp"]
    assert jp["max_drawdown"] == -0.1
    assert jp["annualized_return"] == 0.2
    assert jp["calmar"] == 2.0
    assert jp["benchmark_max_drawdown"] == -0.07
    assert jp["benchmark_annualized_return"] == 0.1
    assert jp["benchmark_calmar"] == 2.0


def test_keep_both_when_both_null() -> None:
    old_jp = _jp(-0.1, -0.05, benchmark_calmar=3.0)
    current = _result({"jp": old_jp})
    kept = _keep_drawdown_values(current, _result({"jp": _jp(None, None)}))
    jp = kept["markets"]["jp"]
    for field in ("max_drawdown", "annualized_return", "calmar"):
        assert jp[field] == old_jp[field]
        assert jp[f"benchmark_{field}"] == old_jp[f"benchmark_{field}"]


def test_keep_null_when_current_also_null() -> None:
    current = _result({"jp": _jp(None, None)})
    kept = _keep_drawdown_values(current, _result({"jp": _jp(None, None, excess_return=0.02)}))
    jp = kept["markets"]["jp"]
    for field in ("max_drawdown", "annualized_return", "calmar"):
        assert jp[field] is None
        assert jp[f"benchmark_{field}"] is None
    assert jp["excess_return"] == 0.02


def test_keep_skips_market_missing_or_not_dict_in_current() -> None:
    current = _result({"jp": "broken"})
    new = _result({"jp": _jp(None, None), "us": _jp(None, None)})
    kept = _keep_drawdown_values(current, new)
    assert kept["markets"]["jp"] == _jp(None, None)
    assert kept["markets"]["us"] == _jp(None, None)


def test_keep_skips_market_not_dict_in_new() -> None:
    current = _result({"jp": _jp()})
    kept = _keep_drawdown_values(current, _result({"jp": "broken"}))
    assert kept["markets"]["jp"] == "broken"


def test_keep_does_not_mutate_input() -> None:
    current = _result({"jp": _jp(-0.1, -0.05)})
    new = _result({"jp": _jp(None, None)})
    before = copy.deepcopy(new)
    kept = _keep_drawdown_values(current, new)
    assert new == before
    assert kept["markets"] is not new["markets"]
    assert kept["markets"]["jp"]["max_drawdown"] == -0.1


# --- _fill_week_benchmark_drawdown -----------------------------------------


def _week_path(tmp_path: Path) -> Path:
    return tmp_path / f"{_WEEK}.json"


def test_fill_no_file_does_not_compute(tmp_path: Path) -> None:
    compute = MagicMock()
    _fill_week_benchmark_drawdown(_WEEK, _WEEK_END, compute, str(tmp_path))
    compute.assert_not_called()
    assert not _week_path(tmp_path).exists()


def test_fill_no_null_field_does_not_compute(tmp_path: Path) -> None:
    data = _result({"jp": _jp(-0.1, -0.05)})
    _write(_week_path(tmp_path), data)
    compute = MagicMock()
    _fill_week_benchmark_drawdown(_WEEK, _WEEK_END, compute, str(tmp_path))
    compute.assert_not_called()
    assert json.loads(_week_path(tmp_path).read_text(encoding="utf-8")) == data


def test_fill_still_null_keeps_file(tmp_path: Path) -> None:
    data = _result({"jp": _jp(-0.1, None)})
    _write(_week_path(tmp_path), data)
    text = _week_path(tmp_path).read_text(encoding="utf-8")
    compute = MagicMock(return_value=_result({"jp": _jp(-0.2, None)}))
    _fill_week_benchmark_drawdown(_WEEK, _WEEK_END, compute, str(tmp_path))
    compute.assert_called_once_with(_WEEK_END + timedelta(days=1))
    assert _week_path(tmp_path).read_text(encoding="utf-8") == text


def test_fill_market_missing_in_new_keeps_file(tmp_path: Path) -> None:
    data = _result({"jp": _jp(-0.1, None)})
    _write(_week_path(tmp_path), data)
    text = _week_path(tmp_path).read_text(encoding="utf-8")
    compute = MagicMock(return_value=_result({"us": _jp(-0.2, -0.03)}))
    _fill_week_benchmark_drawdown(_WEEK, _WEEK_END, compute, str(tmp_path))
    compute.assert_called_once()
    assert _week_path(tmp_path).read_text(encoding="utf-8") == text


def test_fill_writes_only_benchmark_fields(tmp_path: Path) -> None:
    old_jp = _jp(-0.1, None, excess_return=0.01)
    _write(_week_path(tmp_path), _result({"jp": old_jp}))
    new_jp = _jp(-0.3, -0.04, excess_return=0.09, benchmark_calmar=2.5)
    compute = MagicMock(return_value=_result({"jp": new_jp}))
    _fill_week_benchmark_drawdown(_WEEK, _WEEK_END, compute, str(tmp_path))
    written = json.loads(_week_path(tmp_path).read_text(encoding="utf-8"))
    jp = written["markets"]["jp"]
    assert jp["benchmark_max_drawdown"] == -0.04
    assert jp["benchmark_annualized_return"] == 0.1
    assert jp["benchmark_calmar"] == 2.5
    # 口座の欄とほかの欄は今のファイルのまま
    assert jp["max_drawdown"] == -0.1
    assert jp["annualized_return"] == 0.2
    assert jp["calmar"] == 2.0
    assert jp["excess_return"] == 0.01
    assert written["week"] == _WEEK
