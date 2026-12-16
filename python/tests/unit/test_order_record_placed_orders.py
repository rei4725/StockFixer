"""8:50 の記録に、出した注文の明細 placed_orders とその数を写すテスト（#3436）。

stats の order_details をそのまま写す。side は OrderSide の int のまま。
"""

import json
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

from src.trading.brokers.base import OrderSide, OrderType
from src.trading.execution.gate_record import save_order_gate_record
from src.trading.execution.stats import _new_stats, note_order

_NOW = datetime(2026, 12, 16, 8, 50, tzinfo=ZoneInfo("Asia/Tokyo"))


def _save(stats, tmp_path: Path) -> dict:
    with (
        patch("src.trading.execution.gate_record.now_jst", return_value=_NOW),
        patch("src.trading.execution.gate_record.get_results_dir", return_value=str(tmp_path)),
    ):
        path = save_order_gate_record(stats, market="jp", mode="paper")
    assert path is not None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def test_record_has_placed_orders_for_two_orders(tmp_path):
    stats = _new_stats()
    note_order(stats, "7203", OrderSide.BUY, 100, OrderType.LIMIT, 2500.0)
    note_order(stats, "9984", OrderSide.SELL, 200, OrderType.MARKET, 0.0)
    record = _save(stats, tmp_path)
    assert record["placed_order_count"] == 2
    assert record["placed_orders"] == [
        {
            "symbol": "7203",
            "side": int(OrderSide.BUY),
            "qty": 100,
            "price": 2500.0,
            "is_market": False,
        },
        {
            "symbol": "9984",
            "side": int(OrderSide.SELL),
            "qty": 200,
            "price": 0.0,
            "is_market": True,
        },
    ]
    assert record["buy_orders"] == 1
    assert record["sell_orders"] == 1


def test_record_has_empty_placed_orders_when_no_order(tmp_path):
    record = _save(_new_stats(), tmp_path)
    assert record["placed_orders"] == []
    assert record["placed_order_count"] == 0
