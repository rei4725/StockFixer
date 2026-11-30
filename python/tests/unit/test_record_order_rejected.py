"""断られた注文の答えは _record_order が記録しない（#2333）。

送りの答えが断り（status が rejected か order_id が空・None）なら、paper_orders の
補完も paper_real_diff の書き込みもしない。同じ鍵の前の行の注文番号を断りで
上書きしない。
"""

from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from src.domain.ports import TradeDiffSink
from src.domain.types import TradeDiffRecord
from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.trading.brokers.base import OrderSide, OrderType
from src.trading.execution.recording import _record_order


class _KeyedTradeDiffSink(TradeDiffSink):
    """trade_diff_repository と同じく、鍵ごとに紙と実の注文番号を差し替える sink。"""

    def __init__(self) -> None:
        self.rows: dict[tuple[str, str, str, int], dict[str, Any]] = {}

    def record(self, record: TradeDiffRecord) -> None:
        key = (record.market, record.symbol, record.predicted_at, record.side)
        row = self.rows.setdefault(key, {"paper_order_id": None, "real_order_id": None})
        if record.mode == "paper":
            row["paper_order_id"] = record.order_id
        else:
            row["real_order_id"] = record.order_id


def _call(order_result: dict[str, Any], sink: TradeDiffSink, mode: str = "paper") -> None:
    _record_order(
        market="jp",
        predicted_at="",
        symbol="7203",
        side=OrderSide.SELL,
        qty=100,
        signal_price=1000.0,
        order_price=1000.0,
        order_type=OrderType.MARKET,
        order_result=order_result,
        broker=MagicMock(),
        mode=mode,
        trade_diff_sink=sink,
    )


@pytest.mark.parametrize("mode", ["paper", "live"])
@pytest.mark.parametrize(
    "order_result",
    [
        {"order_id": "", "status": "rejected"},
        {"order_id": None, "status": "rejected"},
        {"order_id": "ord-x", "status": "rejected"},
        {"status": "pending"},
    ],
)
def test_rejected_result_is_not_recorded(order_result: dict[str, Any], mode: str) -> None:
    sink = MagicMock(spec=TradeDiffSink)
    with patch("src.trading.execution.recording._link_paper_order_metadata") as mock_link:
        _call(order_result, sink, mode)
    sink.record.assert_not_called()
    mock_link.assert_not_called()


@pytest.mark.parametrize("mode", ["paper", "live"])
def test_rejection_keeps_previous_order_ids_on_same_key(mode: str) -> None:
    sink = _KeyedTradeDiffSink()
    with patch("src.trading.execution.recording._link_paper_order_metadata"):
        _call({"order_id": "ord-paper", "status": "accepted"}, sink, "paper")
        _call({"order_id": "ord-real", "status": "pending"}, sink, "live")
        _call({"order_id": None, "status": "rejected"}, sink, mode)
        _call({"order_id": "", "status": "rejected"}, sink, mode)

    row = sink.rows[("jp", "7203", "", int(OrderSide.SELL))]
    assert row == {"paper_order_id": "ord-paper", "real_order_id": "ord-real"}


@pytest.mark.parametrize("status", ["pending", "accepted"])
def test_accepted_result_is_still_recorded(status: str) -> None:
    sink = InMemoryTradeDiffSink()
    with patch("src.trading.execution.recording._link_paper_order_metadata") as mock_link:
        _call({"order_id": "ord-ok", "status": status}, sink, "paper")
    assert [r.order_id for r in sink.recorded] == ["ord-ok"]
    mock_link.assert_called_once()
