"""連続損失の止めの部品を直に確かめる（#3190）

count_leading_losses の境目（0 の損益は勝ちに数える）と、
recent_trade_pnl_closed_pnls・recent_paper_closed_pnls の SQL の FROM・
引数の並び・返す行を、MagicMock の接続で DB に触れずに確かめる。
"""

from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

from src.trading.brokers.base import OrderSide
from src.trading.consecutive_losses import (
    count_leading_losses,
    recent_paper_closed_pnls,
    recent_trade_pnl_closed_pnls,
)

WINDOW_START = datetime(2026, 12, 10, 6, 0, tzinfo=timezone.utc)


class TestCountLeadingLosses:
    @pytest.mark.parametrize(
        ("rows", "expected"),
        [
            ([], 0),
            ([(0.0,), (-100.0,)], 0),
            ([(-100.0,), (0.0,), (-50.0,)], 1),
            ([(-100.0,), (-200.0,), (-300.0,)], 3),
            ([(500.0,), (-100.0,), (-200.0,)], 0),
        ],
        ids=[
            "empty",
            "zero_first_counts_as_win",
            "loss_zero_loss_stops_at_zero",
            "all_losses",
            "win_first_ignores_later_losses",
        ],
    )
    def test_boundaries(self, rows: list[tuple], expected: int) -> None:
        assert count_leading_losses(rows) == expected


def _con_returning(rows: list[tuple]) -> MagicMock:
    con = MagicMock()
    con.execute.return_value.fetchall.return_value = rows
    return con


class TestRecentTradePnlClosedPnls:
    def test_reads_trade_pnl_with_broker_window_limit_order(self) -> None:
        rows = [(-10.0,), (5.0,)]
        con = _con_returning(rows)

        result = recent_trade_pnl_closed_pnls(con, "sbi", WINDOW_START, 3)

        con.execute.assert_called_once()
        sql, params = con.execute.call_args.args
        assert "FROM trade_pnl" in sql
        assert "closed_at >= %s" in sql
        assert "ORDER BY closed_at DESC" in sql
        assert "LIMIT %s" in sql
        assert params == ["sbi", WINDOW_START, 3]
        assert result == rows
        assert isinstance(result, list)

    def test_converts_fetchall_result_to_list(self) -> None:
        con = MagicMock()
        con.execute.return_value.fetchall.return_value = ((-1.0,), (-2.0,))

        result = recent_trade_pnl_closed_pnls(con, "sbi", WINDOW_START, 2)

        assert result == [(-1.0,), (-2.0,)]
        assert isinstance(result, list)


class TestRecentPaperClosedPnls:
    def test_reads_paper_orders_with_settled_window_and_param_order(self) -> None:
        rows = [(-30.0,), (-20.0,), (0.0,)]
        con = _con_returning(rows)

        result = recent_paper_closed_pnls(con, WINDOW_START, 3)

        con.execute.assert_called_once()
        sql, params = con.execute.call_args.args
        assert "FROM paper_orders" in sql
        assert "COALESCE(settled_at, filled_at) >= %s" in sql
        assert "LIMIT %s" in sql
        assert params == [
            int(OrderSide.SELL),
            int(OrderSide.SHORT_COVER),
            WINDOW_START,
            3,
        ]
        assert result == rows
        assert isinstance(result, list)
