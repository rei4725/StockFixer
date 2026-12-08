"""16:30 の記録の zero_qty_symbols を、株数の計算に入らなかった日は null で書く（#2858）。

リスクのゲート・呼び出し元の指定・相関ゲートで新規買いを止めた日、保有を読めなかった日、
新規買いの判定の手順が落ちた日は zero_qty_symbols と zero_qty_count を null にし、
株数の計算に入って0件だった日の [] と 0 と分ける。読む側（rule_zero_qty_trend）は、
鍵が [] でも門が false か new_buy_step_error のある古い記録を recorded_days に数えない。
"""

import json
import os
from datetime import datetime
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.reporting.order_gate_trend import ROUTE_RULE, build_order_gate_trend
from src.reporting.rule_zero_qty_trend import build_zero_qty_summary, to_zero_qty_days
from src.trading.brokers.base import BrokerBase
from src.trading.rule_execution import execute_rule_paper_trades
from src.utils.data_path_utils import get_results_dir

_NOW = datetime(2026, 11, 20, 16, 30, tzinfo=ZoneInfo("Asia/Tokyo"))
_SIGNALS = [{"symbol": "3099", "signal": 1, "price": 1500.0}]


def _broker() -> MagicMock:
    broker = MagicMock(spec=BrokerBase)
    broker.broker_name = "mock"
    broker.get_positions.return_value = []
    broker.get_short_positions = MagicMock(return_value=[])
    broker.get_pending_buy_symbols = MagicMock(return_value=set())
    broker.send_order.return_value = {"order_id": "ord-2858", "status": "pending"}
    return broker


def _read() -> dict:
    path = os.path.join(get_results_dir(), "orders", "rule", "2026-11-20.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _run(broker, *, gate_ok=True, corr_ok=True, allow_new_buys=True, size=500, signals=None):
    risk = MagicMock()
    risk.evaluate_trading_gate.return_value = MagicMock(is_allowed=gate_ok, reason="止め")
    risk.calc_position_size.return_value = size
    risk.zero_reason = None
    corr = MagicMock(return_value=MagicMock(is_allowed=corr_ok, reason="ENC", enc=1.0))
    with (
        patch("src.trading.rule_execution.RiskManager", return_value=risk),
        patch("src.trading.rule_execution.evaluate_correlation_gate", corr),
        patch("src.trading.rule_execution.get_symbol_sector", return_value="A"),
        patch("src.trading.rule_execution.MAX_POSITIONS", 10),
        patch("src.trading.rule_execution.MAX_SECTOR_POSITIONS", 10),
        patch("src.trading.rule_execution.MAX_ORDERS_PER_RUN", 10),
        patch(
            "src.trading.rule_execution.get_ticker",
            side_effect=lambda market, symbol: f"{symbol}.T",
        ),
        patch("src.trading.execution.gate_record.now_jst", return_value=_NOW),
    ):
        return execute_rule_paper_trades(
            _SIGNALS if signals is None else signals,
            "jp",
            trade_diff_sink=InMemoryTradeDiffSink(),
            broker=broker,
            initial_budget_per_trade=100_000,
            allow_new_buys=allow_new_buys,
            record_gate=True,
        )


def _assert_null(record):
    assert record["zero_qty_symbols"] is None
    assert record["zero_qty_count"] is None


def test_risk_gate_day_writes_null():
    broker = _broker()

    result = _run(broker, gate_ok=False)
    record = _read()

    _assert_null(record)
    assert record["risk_gate_allowed"] is False
    assert result["skip_reasons"] == {"risk_gate": 1}
    broker.send_order.assert_not_called()


def test_caller_stopped_new_buys_writes_null():
    _run(_broker(), allow_new_buys=False)

    _assert_null(_read())


def test_correlation_gate_day_writes_null():
    broker = _broker()

    result = _run(broker, corr_ok=False)
    record = _read()

    _assert_null(record)
    assert record["correlation_gate_allowed"] is False
    assert result["skip_reasons"] == {"correlation_gate": 1}
    broker.send_order.assert_not_called()


def test_positions_unreadable_day_writes_null():
    broker = _broker()
    broker.get_positions.side_effect = RuntimeError("読めない")

    with pytest.raises(RuntimeError):
        _run(broker)
    record = _read()

    _assert_null(record)
    assert record["unjudged_held_symbols"] is None


def test_new_buy_step_error_day_writes_null():
    broker = _broker()
    broker.get_pending_buy_symbols.side_effect = RuntimeError("落ちた")

    with pytest.raises(RuntimeError):
        _run(broker)
    record = _read()

    _assert_null(record)
    assert record["new_buy_step_error"] is not None


def test_sized_day_without_zero_qty_keeps_empty_list_and_zero():
    broker = _broker()

    result = _run(broker, size=0, signals=[{"symbol": "7000", "signal": 1, "price": 200.0}])
    assert result["skip_reasons"] == {"zero_qty": 1}
    record = _read()
    assert record["zero_qty_count"] == 1

    _run(_broker(), size=100, signals=[{"symbol": "7000", "signal": 1, "price": 200.0}])
    record = _read()

    assert record["zero_qty_symbols"] == []
    assert record["zero_qty_count"] == 0


def test_day_without_buy_candidates_keeps_empty_list():
    """新規買いの候補の無い日は相関ゲートを評価しない。止めていないので [] と 0。"""
    _run(_broker(), signals=[{"symbol": "7000", "signal": 0, "price": 200.0}])
    record = _read()

    assert record["correlation_gate_allowed"] is None
    assert record["zero_qty_symbols"] == []
    assert record["zero_qty_count"] == 0


def _zero(symbol):
    return {
        "symbol": symbol,
        "reason": "zero_qty_budget_cap",
        "price": 1500.0,
        "lot_cost": 150000.0,
        "sized_qty": 100,
        "budget": 100000.0,
    }


def _rule(day, zero_rows, **overrides):
    record = {
        "date": day,
        "allow_new_buys": True,
        "risk_gate_allowed": True,
        "correlation_gate_allowed": True,
        "new_buy_step_error": None,
        "zero_qty_symbols": zero_rows,
        "zero_qty_count": None if zero_rows is None else len(zero_rows),
    }
    record.update(overrides)
    return record


def test_gated_old_records_are_not_recorded_days():
    """11-18〜12-08 の形: 株数の計算に届いた4日だけを recorded_days に数える。"""
    records = [
        _rule("2026-11-18", [_zero("3099")]),
        _rule("2026-11-19", []),
        _rule("2026-11-20", [], risk_gate_allowed=False),
        _rule("2026-11-24", [], risk_gate_allowed=False),
        _rule("2026-12-01", [_zero("3099")]),
        _rule("2026-12-08", []),
        _rule("2026-12-09", [], allow_new_buys=False),
        _rule("2026-12-10", [], new_buy_step_error="RuntimeError()"),
        _rule("2026-12-11", None, correlation_gate_allowed=False),
    ]
    for day in ("2026-11-25", "2026-11-26", "2026-11-27", "2026-11-30", "2026-12-02"):
        records.append(_rule(day, [], correlation_gate_allowed=False))

    days = to_zero_qty_days(records)
    summary = build_zero_qty_summary(days).set_index("symbol")

    assert [d.date for d in days] == ["2026-11-18", "2026-11-19", "2026-12-01", "2026-12-08"]
    assert summary.loc["3099", "days"] == 2
    assert summary.loc["3099", "recorded_days"] == 4


def test_record_without_gate_keys_still_counts():
    """門の鍵の無い記録（テストの最小の形）は今までどおり数える。"""
    days = to_zero_qty_days([{"date": "2026-11-19", "zero_qty_symbols": []}])

    assert [d.date for d in days] == ["2026-11-19"]


def test_order_gate_trend_shows_null_zero_qty_count_as_missing():
    records = [
        {"date": "2026-11-19", "route": ROUTE_RULE, "market": "jp", "zero_qty_count": 0},
        {"date": "2026-11-20", "route": ROUTE_RULE, "market": "jp", "zero_qty_count": None},
    ]

    df = build_order_gate_trend(records)

    values = df.set_index("date")["zero_qty_count"]
    assert values["2026-11-19"] == 0
    assert values["2026-11-20"] is pd.NA
