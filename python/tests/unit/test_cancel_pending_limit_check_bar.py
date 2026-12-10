"""ユニットテスト: 8:50 の約定待ちの指値の取り消しの前に、引けた足で指値に届いたかを見る（#2992）

場中の足で届かず据え置いた指値は、9:05 に注文が有効だった日の引けた足で判定され、届いて
いれば指値の値で約定する。8:50 の SL/TP・ホライズン決済・予想の売りの3つの道は、その足で
届いていた注文を取り消さずに飛ばし、届いていない注文だけを取り消す。足を読めないときは飛ばす。
"""

from datetime import datetime
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from tests.unit import test_order_gate_record as gate
from tests.unit.test_pending_exit_no_double import _broker, _long, _sides, _stats

from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.trading.brokers.base import OrderSide, OrderType
from src.trading.brokers.paper.paper_broker import PaperBroker
from src.trading.execution import _check_sl_tp_exits
from src.trading.execution.pending import PendingExits, PendingLimitSell
from src.utils.db._connection import _db_connection

_TODAY = datetime(2026, 12, 10, 8, 50, tzinfo=ZoneInfo("Asia/Tokyo"))
# 前の日（12-09）の 8:50 JST に出た指値の SELL。created_at は tz 無しの UTC
_CREATED = datetime(2026, 12, 8, 23, 50)
_PREDICTED_AT = "20261208_183000"
_LIMIT = 790.0


def _hist(high_on_held_day: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Open": [780.0, 770.0],
            "High": [785.0, high_on_held_day],
            "Low": [760.0, 750.0],
            "Close": [770.0, 760.0],
        },
        index=pd.to_datetime(["2026-12-08", "2026-12-09"]),
    )


_REACHED = _hist(795.0)
_NOT_REACHED = _hist(780.0)
_UNREADABLE = pd.DataFrame(columns=["Open", "High", "Low", "Close"])


@pytest.fixture(autouse=True)
def _clean_orders():
    with _db_connection() as con:
        con.execute("DELETE FROM paper_orders")
    with (
        patch("src.trading.brokers.paper.paper_broker._today_jst", return_value=_TODAY.date()),
        patch("src.trading.brokers.paper.paper_broker._now_jst", return_value=_TODAY),
    ):
        yield
    with _db_connection() as con:
        con.execute("DELETE FROM paper_orders")


def _insert(order_id: str, symbol: str, side: OrderSide, order_type: OrderType, status: str):
    with _db_connection() as con:
        con.execute(
            "INSERT INTO paper_orders (order_id, market, predicted_at, symbol, side, qty, price, "
            "order_type, status, created_at, target_exit_date) "
            "VALUES (%s, 'jp', %s, %s, %s, 100, %s, %s, %s, %s, %s)",
            [
                order_id,
                _PREDICTED_AT if side == OrderSide.SELL else None,
                symbol,
                int(side),
                _LIMIT if side == OrderSide.SELL else 1000.0,
                int(order_type),
                status,
                _CREATED,
                "2026-12-01" if side == OrderSide.BUY else None,
            ],
        )


def _status(order_id: str) -> str:
    with _db_connection() as con:
        row = con.execute(
            "SELECT status FROM paper_orders WHERE order_id = %s", [order_id]
        ).fetchone()
    return str(row[0])


def _paper(hist: pd.DataFrame) -> PaperBroker:
    market_data = MagicMock()
    market_data.get_ohlcv.return_value = hist
    return PaperBroker(market_data, InMemoryTradeDiffSink())


def _wire(broker: MagicMock, hist: pd.DataFrame) -> MagicMock:
    """取り消しと引けた足の判定は、紙の broker の本物を使う。"""
    paper = _paper(hist)
    broker.cancel_order.side_effect = paper.cancel_order
    broker.held_limit_reached = paper.held_limit_reached
    return broker


# --- SL/TP の道 ---------------------------------------------------------------


def _run_sl_tp(broker):
    stats = _stats()
    with (
        patch("src.trading.execution.sl_tp.RiskManager") as risk,
        patch("src.trading.execution.sl_tp._record_order"),
    ):
        risk.return_value.check_sl_tp.return_value = (True, False, "SL")
        triggered = _check_sl_tp_exits(
            broker, "jp", "paper", MagicMock(), stats, InMemoryTradeDiffSink()
        )
    return triggered, stats


def test_sl_tp_keeps_limit_reached_on_closed_bar():
    """前の日の引けた足で指値に届いた SELL は取り消さず、SL/TP を飛ばす"""
    _insert("lim-9000", "9000", OrderSide.SELL, OrderType.LIMIT, "pending")
    broker = _wire(_broker(positions=[_long("9000")]), _REACHED)

    triggered, stats = _run_sl_tp(broker)

    broker.cancel_order.assert_not_called()
    assert _status("lim-9000") == "pending"
    assert _sides(broker, OrderSide.SELL) == []
    assert "9000" not in triggered
    assert stats["pending_exit_skipped_symbols"] == [{"symbol": "9000", "step": "sl_tp"}]


def test_sl_tp_cancels_limit_not_reached_on_closed_bar():
    """前の日の引けた足で届いていない指値は、今までどおり取り消して成行で売る"""
    _insert("lim-9000", "9000", OrderSide.SELL, OrderType.LIMIT, "pending")
    broker = _wire(_broker(positions=[_long("9000")]), _NOT_REACHED)

    triggered, stats = _run_sl_tp(broker)

    assert _status("lim-9000") == "cancelled"
    assert _sides(broker, OrderSide.SELL) == ["9000"]
    assert broker.send_order.call_args.kwargs["order_type"] == OrderType.MARKET
    assert "9000" in triggered
    assert stats["pending_exit_skipped_symbols"] == []


def test_sl_tp_skips_when_bar_unreadable():
    """足を読めないときは取り消さずに飛ばす"""
    _insert("lim-9000", "9000", OrderSide.SELL, OrderType.LIMIT, "pending")
    broker = _wire(_broker(positions=[_long("9000")]), _UNREADABLE)

    triggered, stats = _run_sl_tp(broker)

    broker.cancel_order.assert_not_called()
    assert _status("lim-9000") == "pending"
    assert _sides(broker, OrderSide.SELL) == []
    assert stats["pending_exit_skipped_symbols"] == [{"symbol": "9000", "step": "sl_tp"}]


def test_sl_tp_skips_when_broker_cannot_judge_bar():
    """前の日より前の指値で、broker が引けた足の判定を持たないときも取り消さずに飛ばす"""
    _insert("lim-9000", "9000", OrderSide.SELL, OrderType.LIMIT, "pending")
    broker = _broker(positions=[_long("9000")])

    _, stats = _run_sl_tp(broker)

    broker.cancel_order.assert_not_called()
    assert stats["pending_exit_skipped_symbols"] == [{"symbol": "9000", "step": "sl_tp"}]


# --- ホライズン決済の道 ---------------------------------------------------------


def _run_horizon(hist: pd.DataFrame):
    from src.orchestration.jobs.horizon_exit import exit_expired_positions

    broker = MagicMock()
    broker.broker_name = "paper"
    broker.get_positions.return_value = [{"symbol": "7203", "qty": 100}]
    broker.send_order.return_value = {"order_id": "ORD-NEW", "status": "pending"}
    _wire(broker, hist)
    with (
        patch("src.trading.brokers.paper.paper_broker.PaperBroker", return_value=broker),
        patch("src.orchestration.jobs.horizon_exit.write_horizon_exit_record") as record,
    ):
        assert exit_expired_positions() == []
    return broker, record.call_args.args[5]


def test_horizon_keeps_limit_reached_on_closed_bar():
    _insert("BUY-1", "7203", OrderSide.BUY, OrderType.MARKET, "filled")
    _insert("LIM-1", "7203", OrderSide.SELL, OrderType.LIMIT, "pending")

    broker, skipped = _run_horizon(_REACHED)

    broker.cancel_order.assert_not_called()
    broker.send_order.assert_not_called()
    assert _status("LIM-1") == "pending"
    assert skipped == ["7203"]


def test_horizon_cancels_limit_not_reached_on_closed_bar():
    _insert("BUY-2", "7203", OrderSide.BUY, OrderType.MARKET, "filled")
    _insert("LIM-2", "7203", OrderSide.SELL, OrderType.LIMIT, "pending")

    broker, skipped = _run_horizon(_NOT_REACHED)

    assert _status("LIM-2") == "cancelled"
    broker.send_order.assert_called_once_with("7203", OrderSide.SELL, 100)
    assert skipped == []


def test_horizon_skips_when_bar_unreadable():
    _insert("BUY-3", "7203", OrderSide.BUY, OrderType.MARKET, "filled")
    _insert("LIM-3", "7203", OrderSide.SELL, OrderType.LIMIT, "pending")

    broker, skipped = _run_horizon(_UNREADABLE)

    broker.cancel_order.assert_not_called()
    broker.send_order.assert_not_called()
    assert skipped == ["7203"]


# --- 予想の売りの道 -------------------------------------------------------------


def _run_predict_sell(hist: pd.DataFrame):
    order = PendingLimitSell("lim-9000", "jp", _PREDICTED_AT, _CREATED, _LIMIT)
    pending = PendingExits(
        sells=frozenset({"9000"}),
        limit_only_sells={"9000": ("lim-9000",)},
        limit_sell_orders={"lim-9000": order},
    )
    broker = gate._make_broker()
    paper = _paper(hist)
    broker.held_limit_reached = paper.held_limit_reached
    patches = (
        patch("src.trading.execution.sl_tp._load_pending_exits", return_value=pending),
        patch("src.trading.execution.runner._load_pending_exits", return_value=pending),
    )
    case = gate.TestOrderGateRecord()
    stats, broker = case._run(gate._ALLOWED, gate._CORR_OK, extra_patches=patches, broker=broker)
    return stats, broker


def test_predict_sell_keeps_limit_reached_on_closed_bar():
    stats, broker = _run_predict_sell(_REACHED)

    broker.cancel_order.assert_not_called()
    assert ("9000", OrderSide.SELL) not in gate.TestOrderGateRecord._sent(broker)
    assert stats["pending_exit_skipped_symbols"] == [{"symbol": "9000", "step": "sell"}]


def test_predict_sell_cancels_limit_not_reached_on_closed_bar():
    stats, broker = _run_predict_sell(_NOT_REACHED)

    broker.cancel_order.assert_called_once_with("lim-9000")
    assert ("9000", OrderSide.SELL) in gate.TestOrderGateRecord._sent(broker)
    assert stats["pending_exit_skipped_symbols"] == []


def test_predict_sell_skips_when_bar_unreadable():
    stats, broker = _run_predict_sell(_UNREADABLE)

    broker.cancel_order.assert_not_called()
    assert ("9000", OrderSide.SELL) not in gate.TestOrderGateRecord._sent(broker)
    assert stats["pending_exit_skipped_symbols"] == [{"symbol": "9000", "step": "sell"}]
