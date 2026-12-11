"""ユニットテスト: 8:50 の道で、前の日の引けた足で届かなかった指値の BUY を取り消す（#3008）

前の朝の場中の足で届かず据え置いた指値の BUY は、9:05 に前の日の引けた足で判定され、届かなければ
失効する。8:50 には足が引けているので、届かなかった銘柄は取り消して今朝の買いの候補に戻し、
保有の上限にも数えない。届いた・足を読めない・取り消しが落ちた・成行・紙でない broker は、
今までどおり約定待ちと数える。
"""

from datetime import datetime
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from tests.unit.test_order_execution_pipeline import _make_broker, _make_predictions
from tests.unit.test_pending_buys_in_caps import _run, _unique_sector

from config.settings import MAX_POSITIONS
from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.trading.brokers.base import OrderSide, OrderType
from src.trading.brokers.paper.paper_broker import PaperBroker
from src.trading.execution.selection import _drop_unreached_held_buys
from src.utils.db._connection import _db_connection

_TODAY = datetime(2026, 12, 10, 8, 50, tzinfo=ZoneInfo("Asia/Tokyo"))
# 前の日（12-09）の 8:50 JST に出た指値の BUY。created_at は tz 無しの UTC
_CREATED = datetime(2026, 12, 8, 23, 50)
# 前の日（12-09）の 16:30 JST に出た BUY（引けの後なので、今日の足で判定する）
_CREATED_AFTER_CLOSE = datetime(2026, 12, 9, 7, 30)
# 今日（12-10）の 8:40 JST に出た BUY
_CREATED_TODAY = datetime(2026, 12, 9, 23, 40)
_PREDICTED_AT = "20261208_183000"
_LIMIT = 760.0


def _hist(low_on_held_day: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Open": [780.0, 780.0],
            "High": [790.0, 800.0],
            "Low": [770.0, low_on_held_day],
            "Close": [775.0, 790.0],
        },
        index=pd.to_datetime(["2026-12-08", "2026-12-09"]),
    )


_REACHED = _hist(755.0)
_NOT_REACHED = _hist(770.0)
_UNREADABLE = pd.DataFrame(columns=["Open", "High", "Low", "Close"])


@pytest.fixture(autouse=True)
def _clean_orders():
    with _db_connection() as con:
        con.execute("DELETE FROM paper_orders")
    with (
        patch("src.trading.brokers.paper.paper_broker._today_jst", return_value=_TODAY.date()),
        patch("src.trading.brokers.paper.paper_broker._now_jst", return_value=_TODAY),
        patch("src.trading.execution.sl_tp.now_jst", return_value=_TODAY),
    ):
        yield
    with _db_connection() as con:
        con.execute("DELETE FROM paper_orders")


def _insert(
    order_id: str,
    symbol: str,
    order_type: OrderType = OrderType.LIMIT,
    created_at: datetime = _CREATED,
) -> None:
    with _db_connection() as con:
        con.execute(
            "INSERT INTO paper_orders (order_id, market, predicted_at, symbol, side, qty, price, "
            "order_type, status, created_at) "
            "VALUES (%s, 'jp', %s, %s, %s, 100, %s, %s, 'pending', %s)",
            [
                order_id,
                _PREDICTED_AT,
                symbol,
                int(OrderSide.BUY),
                _LIMIT,
                int(order_type),
                created_at,
            ],
        )


def _status(order_id: str) -> str:
    with _db_connection() as con:
        row = con.execute(
            "SELECT status FROM paper_orders WHERE order_id = %s", [order_id]
        ).fetchone()
    return str(row[0])


def _wire(broker: MagicMock, hist: pd.DataFrame) -> MagicMock:
    """取り消しと引けた足の判定は、紙の broker の本物を使う。"""
    market_data = MagicMock()
    market_data.get_ohlcv.return_value = hist
    paper = PaperBroker(market_data, InMemoryTradeDiffSink())
    broker.cancel_order = MagicMock(side_effect=paper.cancel_order)
    broker.held_limit_reached = paper.held_limit_reached
    return broker


# --- 8:50 の道を通す -----------------------------------------------------------


def test_unreached_buy_is_cancelled_and_bought_again():
    """届かなかった前の日の指値の BUY は取り消され、今朝の買いの候補に戻る"""
    _insert("lim-7200", "7200")
    broker = _wire(_make_broker(), _NOT_REACHED)
    broker.get_pending_buy_symbols = MagicMock(return_value={"7200"})

    stats = _run(broker, _make_predictions(n_buy=1), _unique_sector)

    assert _status("lim-7200") == "cancelled"
    bought = [c.args[0] for c in broker.send_order.call_args_list]
    assert bought == ["7200"]
    assert stats["buy_orders"] == 1


def test_unreached_buy_not_counted_in_position_count():
    """取り消した BUY は保有の上限に数えず、上限の手前の1枠で新しく買う"""
    _insert("lim-P001", "P001")
    held = [{"symbol": f"S{i:03d}", "qty": 100} for i in range(MAX_POSITIONS - 1)]
    broker = _wire(_make_broker(positions=held), _NOT_REACHED)
    broker.get_pending_buy_symbols = MagicMock(return_value={"P001"})

    stats = _run(broker, _make_predictions(n_buy=2), _unique_sector)

    assert _status("lim-P001") == "cancelled"
    assert stats["buy_orders"] == 1


def test_reached_buy_still_fills_position_cap():
    """届いた指値の BUY は取り消さず、今までどおり保有の上限に数える"""
    _insert("lim-P001", "P001")
    held = [{"symbol": f"S{i:03d}", "qty": 100} for i in range(MAX_POSITIONS - 1)]
    broker = _wire(_make_broker(positions=held), _REACHED)
    broker.get_pending_buy_symbols = MagicMock(return_value={"P001"})

    stats = _run(broker, _make_predictions(n_buy=2), _unique_sector)

    broker.cancel_order.assert_not_called()
    assert _status("lim-P001") == "pending"
    assert stats["buy_orders"] == 0


# --- 今までどおり約定待ちと数える -----------------------------------------------


def _drop(broker: MagicMock, symbols: set[str]) -> set[str]:
    return _drop_unreached_held_buys(broker, symbols)


def test_reached_buy_is_kept():
    _insert("lim-7200", "7200")
    broker = _wire(_make_broker(), _REACHED)

    assert _drop(broker, {"7200"}) == {"7200"}
    broker.cancel_order.assert_not_called()
    assert _status("lim-7200") == "pending"


def test_unreadable_bar_is_kept():
    _insert("lim-7200", "7200")
    broker = _wire(_make_broker(), _UNREADABLE)

    assert _drop(broker, {"7200"}) == {"7200"}
    broker.cancel_order.assert_not_called()


def test_buy_after_close_waits_for_today_bar():
    """前の日の引けの後に出た指値は今日の足で判定するので、取り消さない"""
    _insert("lim-7200", "7200", created_at=_CREATED_AFTER_CLOSE)
    broker = _wire(_make_broker(), _NOT_REACHED)

    assert _drop(broker, {"7200"}) == {"7200"}
    broker.cancel_order.assert_not_called()


def test_buy_placed_today_is_kept():
    _insert("lim-7200", "7200", created_at=_CREATED_TODAY)
    broker = _wire(_make_broker(), _NOT_REACHED)

    assert _drop(broker, {"7200"}) == {"7200"}
    broker.cancel_order.assert_not_called()


def test_cancel_failure_is_kept():
    _insert("lim-7200", "7200")
    broker = _wire(_make_broker(), _NOT_REACHED)
    broker.cancel_order = MagicMock(side_effect=RuntimeError("db down"))

    assert _drop(broker, {"7200"}) == {"7200"}
    assert _status("lim-7200") == "pending"


def test_market_buy_is_kept():
    _insert("mkt-7200", "7200", order_type=OrderType.MARKET)
    broker = _wire(_make_broker(), _NOT_REACHED)

    assert _drop(broker, {"7200"}) == {"7200"}
    broker.cancel_order.assert_not_called()


def test_limit_mixed_with_market_is_kept():
    _insert("lim-7200", "7200")
    _insert("mkt-7200", "7200", order_type=OrderType.MARKET)
    broker = _wire(_make_broker(), _NOT_REACHED)

    assert _drop(broker, {"7200"}) == {"7200"}
    broker.cancel_order.assert_not_called()


def test_non_paper_broker_is_kept():
    _insert("lim-7200", "7200")
    broker = _wire(_make_broker(), _NOT_REACHED)
    broker.broker_name = "account_gateway"

    assert _drop(broker, {"7200"}) == {"7200"}
    broker.cancel_order.assert_not_called()
    assert _status("lim-7200") == "pending"


def test_broker_without_judge_is_kept():
    _insert("lim-7200", "7200")
    broker = _make_broker()

    assert _drop(broker, {"7200"}) == {"7200"}
    broker.cancel_order.assert_not_called()


def test_only_unreached_symbol_is_dropped():
    """届かなかった銘柄だけを外し、ほかの約定待ちの銘柄は残す"""
    _insert("lim-7200", "7200")
    broker = _wire(_make_broker(), _NOT_REACHED)

    assert _drop(broker, {"7200", "7201"}) == {"7201"}
    assert _status("lim-7200") == "cancelled"
