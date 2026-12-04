"""8:50 の記録と流れの表の注文の失敗の数 order_failure_count のテスト（#2583）。

errors は params の門の1件と既定の線の保有を含むまま残し、それらを引いた数を
order_failure_count に並べる。数え方は auto_order_notify.order_failure_count と同じ関数。
"""

import json
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pandas as pd

from src.orchestration.jobs import auto_order_notify
from src.reporting.order_gate_trend import ROUTE_MORNING, ROUTE_RULE, build_order_gate_trend
from src.trading.execution import stats as stats_module
from src.trading.execution.gate_record import save_order_gate_record
from src.trading.execution.stats import SL_TP_PARAMS_DEFAULT_STEP, _new_stats

_NOW = datetime(2026, 12, 4, 8, 50, tzinfo=ZoneInfo("Asia/Tokyo"))
_COLUMN = "order_failure_count"


def _params_unreadable_stats():
    """門1件＋既定の線の保有2件＋売りの例外1件で errors は 4。"""
    stats = _new_stats()
    stats["params_unreadable_reason"] = "optimal_params.json を読めない"
    stats["order_exception_symbols"] = [
        {"symbol": "7203", "step": SL_TP_PARAMS_DEFAULT_STEP},
        {"symbol": "9984", "step": SL_TP_PARAMS_DEFAULT_STEP},
        {"symbol": "6758", "step": "sell"},
    ]
    stats["errors"] = 4
    return stats


def _save(stats, tmp_path: Path) -> dict:
    with (
        patch("src.trading.execution.gate_record.now_jst", return_value=_NOW),
        patch("src.trading.execution.gate_record.get_results_dir", return_value=str(tmp_path)),
    ):
        path = save_order_gate_record(stats, market="jp", mode="paper")
    assert path is not None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def test_record_has_errors_and_order_failure_count_side_by_side(tmp_path):
    record = _save(_params_unreadable_stats(), tmp_path)
    assert record["errors"] == 4
    assert record[_COLUMN] == 1


def test_record_order_failure_count_equals_errors_on_normal_morning(tmp_path):
    stats = _new_stats()
    stats["errors"] = 2
    record = _save(stats, tmp_path)
    assert record["errors"] == 2
    assert record[_COLUMN] == 2


def test_notify_and_record_use_the_same_function():
    assert auto_order_notify.order_failure_count is stats_module.order_failure_count
    assert auto_order_notify.order_failure_count(_params_unreadable_stats()) == 1


def _record(day, route, **extra):
    record = {"date": day, "route": route, "market": "jp", "mode": "paper", "buy_orders": 0}
    record.update(extra)
    return record


def _at(df, day, route):
    rows = df[(df["date"] == day) & (df["route"] == route)]
    assert len(rows) == 1
    return rows.iloc[0]


def test_trend_has_order_failure_count_column_and_old_records_are_null():
    records = [
        _record("2026-12-04", ROUTE_MORNING, errors=4, order_failure_count=1),
        # 古い 8:50 の記録（鍵が無い）
        _record("2026-12-03", ROUTE_MORNING, errors=2),
        # 16:30 の記録には鍵が無い
        _record("2026-12-03", ROUTE_RULE, errors=0),
    ]
    df = build_order_gate_trend(records)
    assert _COLUMN in df.columns
    assert df.columns[-1] == _COLUMN
    assert str(df[_COLUMN].dtype) == "Int64"
    new = _at(df, "2026-12-04", ROUTE_MORNING)
    assert int(new["errors"]) == 4
    assert int(new[_COLUMN]) == 1
    assert pd.isna(_at(df, "2026-12-03", ROUTE_MORNING)[_COLUMN])
    assert pd.isna(_at(df, "2026-12-03", ROUTE_RULE)[_COLUMN])


def test_trend_without_key_keeps_columns_unchanged():
    records = [
        _record("2026-12-04", ROUTE_MORNING, errors=4, order_failure_count=1),
        _record("2026-12-03", ROUTE_RULE, errors=0),
    ]
    df = build_order_gate_trend(records)
    without = build_order_gate_trend(
        [{k: v for k, v in r.items() if k != _COLUMN} for r in records]
    )
    assert _COLUMN not in without.columns
    assert list(df.columns[:-1]) == list(without.columns)
