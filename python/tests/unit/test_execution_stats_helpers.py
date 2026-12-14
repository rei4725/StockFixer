"""trading/execution/stats.py の集計の部品を直に呼ぶテスト（#3296）。

8:50 の完了の知らせと results/orders の記録が出す、注文の失敗の数と飛ばしの理由の数の
数え方を部品の単位で留める。
"""

from typing import Any

from src.trading.brokers.base import OrderSide, OrderType
from src.trading.execution.stats import (
    SL_TP_PARAMS_DEFAULT_STEP,
    _new_stats,
    count_params_default_holdings,
    count_params_gate,
    count_skip,
    note_exception,
    note_order,
    note_zero_qty,
    note_zero_qty_exit,
    order_failure_count,
    start_zero_qty,
    start_zero_qty_exits,
)


class TestCountSkip:
    def test_min_change_counts_into_skipped_min_change(self):
        stats = _new_stats()
        count_skip(stats, "min_change")
        assert stats["skipped"] == 1
        assert stats["skip_reasons"] == {"min_change": 1}
        assert stats["skipped_min_change"] == 1

    def test_sell_min_change_counts_into_skipped_min_change(self):
        stats = _new_stats()
        count_skip(stats, "sell_min_change")
        count_skip(stats, "sell_min_change")
        assert stats["skipped"] == 2
        assert stats["skip_reasons"] == {"sell_min_change": 2}
        assert stats["skipped_min_change"] == 2

    def test_max_positions_does_not_count_into_skipped_min_change(self):
        stats = _new_stats()
        count_skip(stats, "max_positions")
        assert stats["skipped"] == 1
        assert stats["skip_reasons"] == {"max_positions": 1}
        assert stats["skipped_min_change"] == 0

    def test_reasons_sum_equals_skipped(self):
        stats = _new_stats()
        for reason in ("min_change", "max_positions", "sell_min_change", "max_positions"):
            count_skip(stats, reason)
        assert stats["skipped"] == 4
        assert sum(stats["skip_reasons"].values()) == stats["skipped"]
        assert stats["skip_reasons"] == {
            "min_change": 1,
            "max_positions": 2,
            "sell_min_change": 1,
        }
        assert stats["skipped_min_change"] == 2


class TestNoteOrder:
    def test_buy_counts_buy_orders(self):
        stats = _new_stats()
        note_order(stats, "7203", OrderSide.BUY, 100, OrderType.MARKET, 0.0)
        assert (stats["buy_orders"], stats["sell_orders"], stats["short_orders"]) == (1, 0, 0)

    def test_sell_counts_sell_orders(self):
        stats = _new_stats()
        note_order(stats, "7203", OrderSide.SELL, 100, OrderType.MARKET, 0.0)
        assert (stats["buy_orders"], stats["sell_orders"], stats["short_orders"]) == (0, 1, 0)

    def test_short_and_short_cover_both_count_short_orders(self):
        stats = _new_stats()
        note_order(stats, "7203", OrderSide.SHORT, 100, OrderType.MARKET, 0.0)
        note_order(stats, "6758", OrderSide.SHORT_COVER, 100, OrderType.MARKET, 0.0)
        assert (stats["buy_orders"], stats["sell_orders"], stats["short_orders"]) == (0, 0, 2)

    def test_market_order_detail_with_none_price(self):
        stats = _new_stats()
        none_price: Any = None
        note_order(stats, "7203", OrderSide.BUY, 200, OrderType.MARKET, none_price)
        assert stats["order_details"] == [
            {
                "symbol": "7203",
                "side": int(OrderSide.BUY),
                "qty": 200,
                "price": 0.0,
                "is_market": True,
            }
        ]

    def test_limit_order_detail_is_not_market(self):
        stats = _new_stats()
        note_order(stats, "6758", OrderSide.SELL, 100, OrderType.LIMIT, 1234.5)
        assert stats["order_details"] == [
            {
                "symbol": "6758",
                "side": int(OrderSide.SELL),
                "qty": 100,
                "price": 1234.5,
                "is_market": False,
            }
        ]


class TestCountParamsDefaultHoldings:
    def test_counts_only_default_step_rows(self):
        stats = _new_stats()
        note_exception(stats, "7203", SL_TP_PARAMS_DEFAULT_STEP)
        note_exception(stats, "6758", "sell")
        note_exception(stats, "9984", SL_TP_PARAMS_DEFAULT_STEP)
        assert count_params_default_holdings(stats) == 2

    def test_none_exception_rows_is_zero(self):
        assert count_params_default_holdings({"order_exception_symbols": None}) == 0

    def test_missing_exception_rows_is_zero(self):
        assert count_params_default_holdings({}) == 0


class TestCountParamsGate:
    def test_reason_present_is_one(self):
        stats = _new_stats()
        stats["params_unreadable_reason"] = "optimal_params.json を読めない"
        assert count_params_gate(stats) == 1

    def test_reason_none_is_zero(self):
        assert count_params_gate(_new_stats()) == 0


class TestOrderFailureCount:
    def test_subtracts_gate_and_default_holdings(self):
        stats = _new_stats()
        stats["errors"] = 3
        stats["params_unreadable_reason"] = "optimal_params.json を読めない"
        note_exception(stats, "7203", SL_TP_PARAMS_DEFAULT_STEP)
        assert order_failure_count(stats) == 1

    def test_plain_errors_without_gate(self):
        stats = _new_stats()
        stats["errors"] = 2
        note_exception(stats, "7203", "buy")
        assert order_failure_count(stats) == 2

    def test_missing_errors_is_zero(self):
        assert order_failure_count({}) == 0


class TestStartZeroQty:
    def test_none_starts_empty_list_in_stats(self):
        stats = _new_stats()
        rows = start_zero_qty(stats)
        assert rows == []
        assert stats["zero_qty_symbols"] is rows

    def test_existing_list_is_returned_as_is(self):
        stats = _new_stats()
        existing: list = [{"symbol": "7203"}]
        stats["zero_qty_symbols"] = existing
        rows = start_zero_qty(stats)
        assert rows is existing
        assert stats["zero_qty_symbols"] is existing
        assert rows == [{"symbol": "7203"}]


class TestStartZeroQtyExits:
    def test_none_starts_empty_list_in_stats(self):
        stats = _new_stats()
        rows = start_zero_qty_exits(stats)
        assert rows == []
        assert stats["zero_qty_exit_skipped_symbols"] is rows

    def test_existing_list_is_returned_as_is(self):
        stats = _new_stats()
        existing: list = [{"symbol": "7203"}]
        stats["zero_qty_exit_skipped_symbols"] = existing
        rows = start_zero_qty_exits(stats)
        assert rows is existing
        assert stats["zero_qty_exit_skipped_symbols"] is existing


class TestNoteZeroQty:
    def test_row_shape_and_lot_cost(self):
        stats = _new_stats()
        note_zero_qty(stats, "7203", "buy", "zero_qty", 2500.0, 100)
        assert stats["zero_qty_symbols"] == [
            {
                "symbol": "7203",
                "side": "buy",
                "reason": "zero_qty",
                "price": 2500.0,
                "lot_cost": 250000.0,
            }
        ]

    def test_appends_to_existing_rows(self):
        stats = _new_stats()
        note_zero_qty(stats, "7203", "buy", "zero_qty", 2500.0, 100)
        note_zero_qty(stats, "6758", "short", "zero_qty", 12.5, 10)
        rows = stats["zero_qty_symbols"]
        assert rows is not None
        assert len(rows) == 2
        assert rows[1]["side"] == "short"
        assert rows[1]["lot_cost"] == 125.0


class TestNoteZeroQtyExit:
    def test_long_uses_hold_qty_key(self):
        stats = _new_stats()
        note_zero_qty_exit(stats, "7203", "sell", {"qty": 100, "hold_qty": 100}, is_short=False)
        assert stats["zero_qty_exit_skipped_symbols"] == [
            {"symbol": "7203", "step": "sell", "qty": 100, "hold_qty": 100}
        ]

    def test_short_uses_pending_qty_key(self):
        stats = _new_stats()
        note_zero_qty_exit(
            stats, "6758", "short_cover", {"qty": 200, "pending_qty": 200}, is_short=True
        )
        assert stats["zero_qty_exit_skipped_symbols"] == [
            {"symbol": "6758", "step": "short_cover", "qty": 200, "pending_qty": 200}
        ]

    def test_none_quantities_become_zero(self):
        stats = _new_stats()
        note_zero_qty_exit(stats, "7203", "sl_tp", {"qty": None, "hold_qty": None}, is_short=False)
        note_zero_qty_exit(stats, "6758", "short_cover", {}, is_short=True)
        assert stats["zero_qty_exit_skipped_symbols"] == [
            {"symbol": "7203", "step": "sl_tp", "qty": 0, "hold_qty": 0},
            {"symbol": "6758", "step": "short_cover", "qty": 0, "pending_qty": 0},
        ]


class TestNoteException:
    def test_row_shape(self):
        stats = _new_stats()
        note_exception(stats, "7203", "sl_tp_check")
        note_exception(stats, "6758", "buy")
        assert stats["order_exception_symbols"] == [
            {"symbol": "7203", "step": "sl_tp_check"},
            {"symbol": "6758", "step": "buy"},
        ]
        assert stats["errors"] == 0
