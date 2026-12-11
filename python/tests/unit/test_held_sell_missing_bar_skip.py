"""ユニットテスト: 8:50 の指値の SELL の取り消しの前に、有効な日の足が欠けた注文を飛ばす（#3029）

前の日の引け（15:30 JST）より前に出た指値の SELL は、有効な日の引けた足が 8:50 にはあるはずで、
足に無いのは足の欠けである。届かないと読んで取り消さず、判定できないとして飛ばす。
前の日の引けの後に出た注文は有効な日が今日で、引けた足がまだ無いのが正しいため、今までどおり取り消す。
"""

from datetime import datetime
from unittest.mock import patch

import pandas as pd
import pytest
from tests.unit import test_cancel_pending_limit_check_bar as base
from tests.unit import test_order_gate_record as gate
from tests.unit.test_pending_exit_no_double import _broker, _long, _sides

from src.trading.brokers.base import OrderSide, OrderType
from src.trading.execution.pending import PendingExits, PendingLimitSell
from src.utils.db._connection import _db_connection

# 前の日（12-09）の 8:50 JST に出た注文（base._CREATED）と、前の日の 16:30 JST に出た注文
_CREATED_MORNING = base._CREATED
_CREATED_AFTER_CLOSE = datetime(2026, 12, 9, 7, 30)

# 注文の有効な日（12-09）の足が欠けた足
_MISSING_HELD_DAY = pd.DataFrame(
    {
        "Open": [790.0, 780.0],
        "High": [800.0, 785.0],
        "Low": [770.0, 760.0],
        "Close": [780.0, 770.0],
    },
    index=pd.to_datetime(["2026-12-07", "2026-12-08"]),
)


@pytest.fixture(autouse=True)
def _today():
    """今日を 2026-12-10 8:50 JST に固定し、紙の注文を空にする。"""
    with _db_connection() as con:
        con.execute("DELETE FROM paper_orders")
    with (
        patch("src.trading.brokers.paper.paper_broker._today_jst", return_value=base._TODAY.date()),
        patch("src.trading.brokers.paper.paper_broker._now_jst", return_value=base._TODAY),
        patch("src.trading.execution.sl_tp.now_jst", return_value=base._TODAY),
    ):
        yield
    with _db_connection() as con:
        con.execute("DELETE FROM paper_orders")


def _insert(
    order_id: str, symbol: str, side: OrderSide, order_type: OrderType, status: str, created
):
    with _db_connection() as con:
        con.execute(
            "INSERT INTO paper_orders (order_id, market, predicted_at, symbol, side, qty, price, "
            "order_type, status, created_at, target_exit_date) "
            "VALUES (%s, 'jp', %s, %s, %s, 100, %s, %s, %s, %s, %s)",
            [
                order_id,
                base._PREDICTED_AT if side == OrderSide.SELL else None,
                symbol,
                int(side),
                base._LIMIT if side == OrderSide.SELL else 1000.0,
                int(order_type),
                status,
                created,
                "2026-12-01" if side == OrderSide.BUY else None,
            ],
        )


# --- SL/TP の道 ---------------------------------------------------------------


def test_sl_tp_skips_morning_order_when_held_day_bar_missing():
    """前の朝に出た指値で有効な日の足が欠けたときは、取り消さずに SL/TP を飛ばす"""
    _insert("lim-9000", "9000", OrderSide.SELL, OrderType.LIMIT, "pending", _CREATED_MORNING)
    broker = base._wire(_broker(positions=[_long("9000")]), _MISSING_HELD_DAY)

    triggered, stats = base._run_sl_tp(broker)

    broker.cancel_order.assert_not_called()
    assert base._status("lim-9000") == "pending"
    assert _sides(broker, OrderSide.SELL) == []
    assert "9000" not in triggered
    assert stats["pending_exit_skipped_symbols"] == [{"symbol": "9000", "step": "sl_tp"}]


def test_sl_tp_cancels_order_placed_after_previous_close():
    """前の日の引けの後に出た指値は、有効な日が今日なので今までどおり取り消して成行で売る"""
    _insert("lim-9000", "9000", OrderSide.SELL, OrderType.LIMIT, "pending", _CREATED_AFTER_CLOSE)
    broker = base._wire(_broker(positions=[_long("9000")]), base._REACHED)

    triggered, stats = base._run_sl_tp(broker)

    assert base._status("lim-9000") == "cancelled"
    assert _sides(broker, OrderSide.SELL) == ["9000"]
    assert broker.send_order.call_args.kwargs["order_type"] == OrderType.MARKET
    assert "9000" in triggered
    assert stats["pending_exit_skipped_symbols"] == []


# --- ホライズン決済の道 ---------------------------------------------------------


def test_horizon_skips_morning_order_when_held_day_bar_missing():
    _insert("BUY-1", "7203", OrderSide.BUY, OrderType.MARKET, "filled", _CREATED_MORNING)
    _insert("LIM-1", "7203", OrderSide.SELL, OrderType.LIMIT, "pending", _CREATED_MORNING)

    broker, skipped = base._run_horizon(_MISSING_HELD_DAY)

    broker.cancel_order.assert_not_called()
    broker.send_order.assert_not_called()
    assert base._status("LIM-1") == "pending"
    assert skipped == ["7203"]


def test_horizon_cancels_order_placed_after_previous_close():
    _insert("BUY-2", "7203", OrderSide.BUY, OrderType.MARKET, "filled", _CREATED_MORNING)
    _insert("LIM-2", "7203", OrderSide.SELL, OrderType.LIMIT, "pending", _CREATED_AFTER_CLOSE)

    broker, skipped = base._run_horizon(base._REACHED)

    assert base._status("LIM-2") == "cancelled"
    broker.send_order.assert_called_once_with("7203", OrderSide.SELL, 100)
    assert skipped == []


# --- 予想の売りの道 -------------------------------------------------------------


def _run_predict_sell(hist: pd.DataFrame, created):
    order = PendingLimitSell("lim-9000", "jp", base._PREDICTED_AT, created, base._LIMIT)
    pending = PendingExits(
        sells=frozenset({"9000"}),
        limit_only_sells={"9000": ("lim-9000",)},
        limit_sell_orders={"lim-9000": order},
    )
    broker = gate._make_broker()
    broker.held_limit_reached = base._paper(hist).held_limit_reached
    patches = (
        patch("src.trading.execution.sl_tp._load_pending_exits", return_value=pending),
        patch("src.trading.execution.runner._load_pending_exits", return_value=pending),
    )
    case = gate.TestOrderGateRecord()
    return case._run(gate._ALLOWED, gate._CORR_OK, extra_patches=patches, broker=broker)


def test_predict_sell_skips_morning_order_when_held_day_bar_missing():
    stats, broker = _run_predict_sell(_MISSING_HELD_DAY, _CREATED_MORNING)

    broker.cancel_order.assert_not_called()
    assert ("9000", OrderSide.SELL) not in gate.TestOrderGateRecord._sent(broker)
    assert stats["pending_exit_skipped_symbols"] == [{"symbol": "9000", "step": "sell"}]


def test_predict_sell_cancels_order_placed_after_previous_close():
    stats, broker = _run_predict_sell(base._REACHED, _CREATED_AFTER_CLOSE)

    broker.cancel_order.assert_called_once_with("lim-9000")
    assert ("9000", OrderSide.SELL) in gate.TestOrderGateRecord._sent(broker)
    assert stats["pending_exit_skipped_symbols"] == []
