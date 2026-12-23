"""16:30 の記録に、出した新規買いの銘柄ごとの行を写す（#3396）。

placed_buy_symbols の行は symbol・price・sized_qty（calc_position_size の株数）・
budget_cap_qty（1銘柄の予算の上限の株数）・qty（出した株数）。株数の計算に入らなかった日
（ゲートで止めた・保有を読めない）は zero_qty_symbols と同じく null。断られた買いは入れない。
"""

import json
import os
from datetime import datetime
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pytest

from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.trading.brokers.base import BrokerBase
from src.trading.rule_execution import execute_rule_paper_trades
from src.utils.data_path_utils import get_results_dir

_NOW = datetime(2026, 12, 8, 16, 30, tzinfo=ZoneInfo("Asia/Tokyo"))
_SIGNALS = [{"symbol": "7201", "signal": 1, "price": 232.0}]


def _broker() -> MagicMock:
    broker = MagicMock(spec=BrokerBase)
    broker.broker_name = "mock"
    broker.get_positions.return_value = []
    broker.get_short_positions = MagicMock(return_value=[])
    broker.get_pending_buy_symbols = MagicMock(return_value=set())
    broker.send_order.return_value = {"order_id": "ord-3396", "status": "pending"}
    return broker


def _read() -> dict:
    path = os.path.join(get_results_dir(), "orders", "rule", "2026-12-08.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _run(
    broker,
    *,
    size=4000,
    gate_ok=True,
    corr_ok=True,
    allow_new_buys=True,
    signals=None,
    budget=100_000,
):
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
        # 予算は明示して渡す。None は渡さない既定（本番の 16:30 と同じ。#1925）
        return execute_rule_paper_trades(
            _SIGNALS if signals is None else signals,
            "jp",
            initial_budget_per_trade=budget,
            trade_diff_sink=InMemoryTradeDiffSink(),
            broker=broker,
            allow_new_buys=allow_new_buys,
            record_gate=True,
        )


def test_budget_cap_decides_qty_row():
    broker = _broker()

    result = _run(broker, size=4000)
    record = _read()

    assert record["placed_buy_symbols"] == [
        {"symbol": "7201", "price": 232.0, "sized_qty": 4000, "budget_cap_qty": 400, "qty": 400}
    ]
    assert result["buy_orders"] == 1
    assert broker.send_order.call_args.kwargs["qty"] == 400


def test_default_budget_has_no_cap_row():
    broker = _broker()

    _run(broker, size=4000, budget=None)
    record = _read()

    assert record["placed_buy_symbols"] == [
        {"symbol": "7201", "price": 232.0, "sized_qty": 4000, "budget_cap_qty": None, "qty": 4000}
    ]
    assert broker.send_order.call_args.kwargs["qty"] == 4000


def test_sized_qty_under_budget_cap_is_placed_as_is():
    _run(_broker(), size=100)
    record = _read()

    rows = record["placed_buy_symbols"]
    assert len(rows) == 1
    assert rows[0]["sized_qty"] == 100
    assert rows[0]["qty"] == 100
    assert rows[0]["budget_cap_qty"] == 400


def test_rejected_buy_is_not_listed():
    broker = _broker()
    broker.send_order.return_value = {"status": "rejected"}

    result = _run(broker)
    record = _read()

    assert record["placed_buy_symbols"] == []
    assert result["errors"] == 1


def test_zero_qty_buy_is_not_listed():
    _run(_broker(), size=0)
    record = _read()

    assert record["placed_buy_symbols"] == []
    assert record["zero_qty_count"] == 1


def test_risk_gate_day_writes_null():
    _run(_broker(), gate_ok=False)

    assert _read()["placed_buy_symbols"] is None


def test_caller_stopped_new_buys_writes_null():
    _run(_broker(), allow_new_buys=False)

    assert _read()["placed_buy_symbols"] is None


def test_correlation_gate_day_writes_null():
    _run(_broker(), corr_ok=False)

    assert _read()["placed_buy_symbols"] is None


def test_positions_unreadable_day_writes_null():
    broker = _broker()
    broker.get_positions.side_effect = RuntimeError("読めない")

    with pytest.raises(RuntimeError):
        _run(broker)

    assert _read()["placed_buy_symbols"] is None
