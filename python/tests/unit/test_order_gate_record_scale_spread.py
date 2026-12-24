"""
ユニットテスト: 8:50 の記録に、銘柄ごとの閾値の倍率の散らばりを書く（#3861）

最小・最大・床（0.5）と天井（2.0）に張り付いた銘柄の数・数えた銘柄の数を写す。
threshold_scale 列が無い・空の予想では5つとも null。中央値の threshold_scale は変えない。
"""

import json
from datetime import datetime
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.trading.execution.gate_record import note_gate_values, save_order_gate_record
from src.trading.execution.params import threshold_scale_spread
from src.trading.execution.stats import _new_stats
from src.trading.types import CorrelationGateResult, TradingGateStatus

_NOW = datetime(2026, 12, 25, 8, 50, tzinfo=ZoneInfo("Asia/Tokyo"))
_GATE = TradingGateStatus(
    is_allowed=True, stop_active=False, daily_loss=0.0, daily_loss_limit=15_630.0
)
_CORR = CorrelationGateResult(
    is_allowed=True, enc=3.0, enc_threshold=2.0, avg_correlation=0.1, n_symbols=2
)
_SPREAD_KEYS = (
    "threshold_scale_min",
    "threshold_scale_max",
    "threshold_scale_at_floor_count",
    "threshold_scale_at_cap_count",
    "threshold_scale_n",
)


def _predictions(scales):
    rows = [
        {"symbol": f"S{i}", "multi_horizon_score": 0.01, "threshold_scale": s}
        for i, s in enumerate(scales)
    ]
    return pd.DataFrame(rows, columns=["symbol", "multi_horizon_score", "threshold_scale"])


def _record(tmp_path, predictions):
    stats = _new_stats()
    note_gate_values(stats, _GATE, _CORR, predictions, set())
    with (
        patch("src.trading.execution.gate_record.now_jst", return_value=_NOW),
        patch("src.trading.execution.gate_record.get_results_dir", return_value=str(tmp_path)),
    ):
        path = save_order_gate_record(stats, market="jp", mode="paper")
    assert path is not None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def test_spread_is_recorded(tmp_path):
    """0.5・0.5・1.0・2.0 の4銘柄で、最小 0.5・最大 2.0・床 2・天井 1・数 4 が書かれる"""
    record = _record(tmp_path, _predictions([0.5, 0.5, 1.0, 2.0]))
    assert record["threshold_scale_min"] == 0.5
    assert record["threshold_scale_max"] == 2.0
    assert record["threshold_scale_at_floor_count"] == 2
    assert record["threshold_scale_at_cap_count"] == 1
    assert record["threshold_scale_n"] == 4
    # 中央値の鍵は今までどおり
    assert record["threshold_scale"] == 0.75


def test_spread_is_null_without_column(tmp_path):
    """threshold_scale 列の無い予想では5つとも null"""
    frame = _predictions([1.0]).drop(columns=["threshold_scale"])
    record = _record(tmp_path, frame)
    for key in _SPREAD_KEYS:
        assert record[key] is None, key
    assert record["threshold_scale"] == 1.0


def test_spread_is_null_for_empty_predictions(tmp_path):
    """空の予想では5つとも null"""
    record = _record(tmp_path, _predictions([]))
    for key in _SPREAD_KEYS:
        assert record[key] is None, key


@pytest.mark.parametrize(
    "frame",
    [
        pd.DataFrame(),
        pd.DataFrame({"threshold_scale": [None, "x"]}),
    ],
)
def test_spread_function_returns_none(frame):
    """列が無い・数えられる値が無いときは5つとも None"""
    assert threshold_scale_spread(frame) == {key: None for key in _SPREAD_KEYS}
