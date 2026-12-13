"""paper の mark_filled と read_pending_buy_order_id の直のテスト（#3205）"""

from datetime import datetime
from unittest.mock import MagicMock

from src.trading.brokers.base import OrderSide
from src.trading.brokers.paper.fill import mark_filled
from src.trading.brokers.paper.order_queries import read_pending_buy_order_id


class TestReadPendingBuyOrderId:
    def test_returns_order_id_when_pending(self) -> None:
        con = MagicMock()
        con.execute.return_value.fetchone.return_value = ("o1",)
        assert read_pending_buy_order_id(con, "7203") == "o1"
        assert con.execute.call_args.args == (
            "SELECT order_id FROM paper_orders "
            "WHERE symbol=%s AND side=%s AND status='pending' LIMIT 1",
            ["7203", int(OrderSide.BUY)],
        )

    def test_returns_none_when_no_pending(self) -> None:
        con = MagicMock()
        con.execute.return_value.fetchone.return_value = None
        assert read_pending_buy_order_id(con, "7203") is None


class TestMarkFilled:
    def test_without_times_uses_current_timestamp(self) -> None:
        con = MagicMock()
        mark_filled(con, "o1", 100, 1000.0)
        assert con.execute.call_args_list[-1].args == (
            "UPDATE paper_orders SET status='filled', qty=%s, "
            "fill_price=%s, filled_at=CURRENT_TIMESTAMP, "
            "settled_at=CURRENT_TIMESTAMP WHERE order_id=%s",
            [100, 1000.0, "o1"],
        )
        assert con.execute.call_count == 1

    def test_with_times_writes_given_values(self) -> None:
        con = MagicMock()
        filled_at = datetime(2026, 3, 16, 6, 30)
        settled_at = datetime(2026, 3, 17, 0, 5)
        mark_filled(con, "o1", 100, 990.0, filled_at, settled_at)
        assert con.execute.call_args_list[-1].args == (
            "UPDATE paper_orders SET status='filled', qty=%s, "
            "fill_price=%s, filled_at=%s, settled_at=%s WHERE order_id=%s",
            [100, 990.0, filled_at, settled_at, "o1"],
        )
        assert con.execute.call_count == 1
