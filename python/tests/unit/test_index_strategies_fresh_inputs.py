"""is_report_fresh の計算の値と期間の頭の比べ（#3233）。結果のファイルは tmp_path に書く。"""

import json
from dataclasses import asdict
from datetime import date
from typing import Any

import pytest

from src.backtest.index_strategies_code_version import index_strategies_code_version
from src.backtest.index_strategies_report import (
    HISTORY_START,
    REQUIRED_REPORT_KEYS,
    IndexStrategyParams,
    is_report_fresh,
)

_TODAY = date(2026, 12, 5)
_FILE = "2026-11-28.json"


def _content(params: Any, period: Any) -> dict:
    """REQUIRED_REPORT_KEYS がそろい、params と period を書いた結果のファイルの中身。"""
    content: dict = {key: {} for key in REQUIRED_REPORT_KEYS}
    content["code_version"] = index_strategies_code_version()
    content["params"] = params
    content["period"] = period
    return content


def _write(tmp_path, content: dict) -> str:
    (tmp_path / _FILE).write_text(json.dumps(content), encoding="utf-8")
    return str(tmp_path)


def _fresh(output_dir: str) -> bool:
    return is_report_fresh(
        output_dir, _TODAY, params=IndexStrategyParams(), requested_start=HISTORY_START
    )


def test_baseline_same_params_and_start_is_fresh(tmp_path):
    """下の False が鍵の違いだけで起きていることの対照。"""
    output_dir = _write(
        tmp_path, _content(asdict(IndexStrategyParams()), {"requested_start": HISTORY_START})
    )

    assert _fresh(output_dir)


def test_false_when_only_one_way_cost_differs(tmp_path):
    params = asdict(IndexStrategyParams())
    params["one_way_cost"] = params["one_way_cost"] + 0.001
    output_dir = _write(tmp_path, _content(params, {"requested_start": HISTORY_START}))

    assert not _fresh(output_dir)


def test_false_when_one_way_cost_key_is_missing(tmp_path):
    # #3165 より前のコードの書いた params の形
    params = asdict(IndexStrategyParams())
    del params["one_way_cost"]
    output_dir = _write(tmp_path, _content(params, {"requested_start": HISTORY_START}))

    assert not _fresh(output_dir)


def test_false_when_written_params_has_extra_key(tmp_path):
    params = {**asdict(IndexStrategyParams()), "old_only_key": 1.0}
    output_dir = _write(tmp_path, _content(params, {"requested_start": HISTORY_START}))

    assert not _fresh(output_dir)


@pytest.mark.parametrize("params", [[1], "params", None, 1])
def test_false_when_params_is_not_dict(tmp_path, params):
    output_dir = _write(tmp_path, _content(params, {"requested_start": HISTORY_START}))

    assert not _fresh(output_dir)


@pytest.mark.parametrize("period", [[HISTORY_START], HISTORY_START, None])
def test_false_when_period_is_not_dict(tmp_path, period):
    output_dir = _write(tmp_path, _content(asdict(IndexStrategyParams()), period))

    assert not _fresh(output_dir)


def test_period_not_compared_without_requested_start(tmp_path):
    output_dir = _write(
        tmp_path,
        _content(asdict(IndexStrategyParams()), {"requested_start": "2000-01-03"}),
    )

    assert is_report_fresh(output_dir, _TODAY, params=IndexStrategyParams())
    # 同じファイルでも requested_start を渡せば期間の頭の違いで False
    assert not _fresh(output_dir)
