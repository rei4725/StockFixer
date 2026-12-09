"""16:30 の記録で保有を読めず発注を中止した日は、飛ばしの欄を null で書く（#2894）。

保有を読めなかった日はシグナルを走査しないので、skip_reasons・skipped・stopped_buy_symbols・
stopped_buy_count を null にし、走査して止めた買いが0件だった日の {}・0・[]・0 と分ける。
走査した日は今までどおり dict・数・リストで書く。読む側（order_gate_trend）は null の日の
skip_<理由> と skipped を欠け（pd.NA）にする。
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
from src.trading.brokers.base import BrokerBase
from src.trading.rule_execution import execute_rule_paper_trades
from src.utils.data_path_utils import get_results_dir

_NOW = datetime(2026, 12, 9, 16, 30, tzinfo=ZoneInfo("Asia/Tokyo"))
_SIGNALS = [{"symbol": "3099", "signal": 1, "price": 1500.0}]
_NULL_KEYS = ("skip_reasons", "skipped", "stopped_buy_symbols", "stopped_buy_count")


def _broker() -> MagicMock:
    broker = MagicMock(spec=BrokerBase)
    broker.broker_name = "mock"
    broker.get_positions.return_value = []
    broker.get_short_positions = MagicMock(return_value=[])
    broker.get_pending_buy_symbols = MagicMock(return_value=set())
    broker.send_order.return_value = {"order_id": "ord-2894", "status": "pending"}
    return broker


def _read() -> dict:
    path = os.path.join(get_results_dir(), "orders", "rule", "2026-12-09.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _run(broker, *, gate_ok=True, signals=None):
    risk = MagicMock()
    risk.evaluate_trading_gate.return_value = MagicMock(is_allowed=gate_ok, reason="止め")
    risk.calc_position_size.return_value = 100
    risk.zero_reason = None
    corr = MagicMock(return_value=MagicMock(is_allowed=True, reason="ENC", enc=1.0))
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
            record_gate=True,
        )


def test_positions_unreadable_day_writes_null_skip_fields():
    broker = _broker()
    error = RuntimeError("保有を読めない")
    broker.get_positions.side_effect = error

    with pytest.raises(RuntimeError) as raised:
        _run(broker)
    record = _read()

    assert raised.value is error
    for key in _NULL_KEYS:
        assert record[key] is None, key
    assert record["failed_symbols"] == []
    assert record["failed_count"] == 0
    assert record["buy_orders"] == 0
    assert record["sell_orders"] == 0
    assert record["errors"] == 0
    broker.send_order.assert_not_called()


def test_risk_gate_day_keeps_dict_list_and_counts():
    result = _run(_broker(), gate_ok=False)
    record = _read()

    assert result["skip_reasons"] == {"risk_gate": 1}
    assert record["skip_reasons"] == {"risk_gate": 1}
    assert record["skipped"] == 1
    assert record["stopped_buy_symbols"] == [{"symbol": "3099", "reason": "risk_gate"}]
    assert record["stopped_buy_count"] == 1


def test_scanned_day_without_stopped_buys_keeps_empty_values():
    _run(_broker(), signals=[{"symbol": "7000", "signal": 0, "price": 200.0}])
    record = _read()

    assert isinstance(record["skip_reasons"], dict)
    assert isinstance(record["skipped"], int)
    assert record["stopped_buy_symbols"] == []
    assert record["stopped_buy_count"] == 0


def test_order_gate_trend_reads_null_skip_fields_as_missing():
    records = [
        {
            "date": "2026-12-08",
            "route": ROUTE_RULE,
            "market": "jp",
            "skipped": 1,
            "skip_reasons": {"risk_gate": 1},
        },
        {
            "date": "2026-12-09",
            "route": ROUTE_RULE,
            "market": "jp",
            "skipped": None,
            "skip_reasons": None,
            "new_buy_step_error": "RuntimeError()",
        },
    ]

    df = build_order_gate_trend(records).set_index("date")

    assert df.loc["2026-12-08", "skip_risk_gate"] == 1
    assert df.loc["2026-12-08", "skipped"] == 1
    assert df.loc["2026-12-09", "skip_risk_gate"] is pd.NA
    assert df.loc["2026-12-09", "skipped"] is pd.NA
