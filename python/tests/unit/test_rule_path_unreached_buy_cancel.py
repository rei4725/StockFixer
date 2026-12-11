"""ユニットテスト: 16:30 のルールの道で、今朝の指値の BUY が今日の引けた足で届かなければ取り消す（#3049）

今朝 8:50 に出た指値の BUY は、翌朝 9:05 に今日の引けた足で判定され、届かなければ失効する。16:30 には
今日の足が引けているので、届かなかった銘柄は取り消してルールの買いの候補に戻し、保有の上限・業種・
相関の数えにも入れない。届いた・足が引けていない・読めない・取り消しが落ちた・成行・紙でない broker は
今までどおり約定待ちと数える。
"""

from datetime import datetime
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from tests.unit.test_order_execution_pipeline import _make_broker

from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.trading.brokers.base import BrokerBase, OrderSide, OrderType
from src.trading.brokers.paper.paper_broker import PaperBroker
from src.trading.execution.selection import _drop_unreached_held_buys
from src.trading.rule_execution import execute_rule_paper_trades
from src.utils.db._connection import _db_connection

_NOW = datetime(2026, 12, 10, 16, 30, tzinfo=ZoneInfo("Asia/Tokyo"))
# 今朝（12-10）の 8:50 JST に出た指値の BUY。created_at は tz 無しの UTC
_CREATED_THIS_MORNING = datetime(2026, 12, 9, 23, 50)
# 今日（12-10）の 16:30 JST の前の回が出した BUY（引けの後なので、明日の足で判定する）
_CREATED_AFTER_CLOSE = datetime(2026, 12, 10, 7, 30)
_PREDICTED_AT = "20261209_183000"
_LIMIT = 760.0


def _hist(low_today: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Open": [780.0, 780.0],
            "High": [790.0, 800.0],
            "Low": [770.0, low_today],
            "Close": [775.0, 790.0],
        },
        index=pd.to_datetime(["2026-12-09", "2026-12-10"]),
    )


_REACHED = _hist(755.0)
_NOT_REACHED = _hist(770.0)
_NOT_CLOSED = _hist(770.0).iloc[:1]
_UNREADABLE = pd.DataFrame(columns=["Open", "High", "Low", "Close"])


@pytest.fixture(autouse=True)
def _clean_orders():
    with _db_connection() as con:
        con.execute("DELETE FROM paper_orders")
    with (
        patch("src.trading.brokers.paper.paper_broker._today_jst", return_value=_NOW.date()),
        patch("src.trading.brokers.paper.paper_broker._now_jst", return_value=_NOW),
        patch("src.trading.execution.sl_tp.now_jst", return_value=_NOW),
        patch("src.trading.execution.selection.now_jst", return_value=_NOW),
    ):
        yield
    with _db_connection() as con:
        con.execute("DELETE FROM paper_orders")


def _insert(
    order_id: str,
    symbol: str,
    order_type: OrderType = OrderType.LIMIT,
    created_at: datetime = _CREATED_THIS_MORNING,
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


def _drop(broker: MagicMock, symbols: set[str]) -> set[str]:
    return _drop_unreached_held_buys(broker, symbols, after_close=True)


# --- 取り消して外す -------------------------------------------------------------


def test_this_morning_unreached_buy_is_cancelled_after_close():
    """今朝の指値が今日の引けた足で届かなければ、16:30 で取り消して外す"""
    _insert("lim-7200", "7200")
    broker = _wire(_make_broker(), _NOT_REACHED)

    assert _drop(broker, {"7200", "7201"}) == {"7201"}
    assert _status("lim-7200") == "cancelled"


def test_this_morning_unreached_buy_is_kept_at_850_path():
    """8:50 の道（after_close なし）は今朝の注文に当たらない（#3008 の動きのまま）"""
    _insert("lim-7200", "7200")
    broker = _wire(_make_broker(), _NOT_REACHED)

    assert _drop_unreached_held_buys(broker, {"7200"}) == {"7200"}
    broker.cancel_order.assert_not_called()


# --- 今までどおり約定待ちと数える -----------------------------------------------


@pytest.mark.parametrize("hist", [_REACHED, _NOT_CLOSED, _UNREADABLE])
def test_reached_or_unjudgeable_buy_is_kept(hist: pd.DataFrame):
    _insert("lim-7200", "7200")
    broker = _wire(_make_broker(), hist)

    assert _drop(broker, {"7200"}) == {"7200"}
    broker.cancel_order.assert_not_called()
    assert _status("lim-7200") == "pending"


def test_buy_after_close_today_is_kept():
    """今日の引けの後に出た指値は明日の足で判定するので、取り消さない"""
    _insert("lim-7200", "7200", created_at=_CREATED_AFTER_CLOSE)
    broker = _wire(_make_broker(), _NOT_REACHED)

    assert _drop(broker, {"7200"}) == {"7200"}
    broker.cancel_order.assert_not_called()


def test_cancel_failure_is_kept():
    _insert("lim-7200", "7200")
    broker = _wire(_make_broker(), _NOT_REACHED)
    broker.cancel_order = MagicMock(side_effect=RuntimeError("db down"))

    assert _drop(broker, {"7200"}) == {"7200"}
    assert _status("lim-7200") == "pending"


@pytest.mark.parametrize("created_at", [_CREATED_THIS_MORNING, _CREATED_AFTER_CLOSE])
def test_market_buy_is_kept(created_at: datetime):
    """成行の BUY（前の日のルールの道が出した成行を含む）は取り消さない"""
    _insert("mkt-7200", "7200", order_type=OrderType.MARKET, created_at=created_at)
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


# --- 16:30 の道（execute_rule_paper_trades）を通す -------------------------------


def _long(symbol: str) -> dict:
    return {"symbol": symbol, "qty": 100, "avg_price": 1000.0, "current_price": 1000.0}


def _rule_broker(positions: list[dict], hist: pd.DataFrame) -> MagicMock:
    """紙の broker。約定待ちの読み込み・取り消し・引けた足の判定は本物の PaperBroker を使う。"""
    market_data = MagicMock()
    market_data.get_ohlcv.return_value = hist
    paper = PaperBroker(market_data, InMemoryTradeDiffSink())
    broker = MagicMock(spec=BrokerBase)
    broker.broker_name = "paper"
    broker.get_positions.return_value = positions
    broker.get_short_positions.return_value = []
    broker.send_order.return_value = {"order_id": "ord-3049", "status": "pending"}
    broker.get_pending_buy_symbols = MagicMock(side_effect=paper.get_pending_buy_symbols)
    broker.cancel_order = MagicMock(side_effect=paper.cancel_order)
    broker.held_limit_reached = paper.held_limit_reached
    return broker


def _run_rule(
    broker: MagicMock, signals: list[dict], *, max_sector: int = 10, sectors: dict | None = None
) -> dict:
    risk = MagicMock()
    risk.evaluate_trading_gate.return_value = MagicMock(is_allowed=True, reason=None)
    risk.calc_position_size.return_value = 100
    corr = MagicMock(return_value=MagicMock(is_allowed=True, reason=None))
    sector_map = sectors or {}
    with (
        patch("src.trading.rule_execution.RiskManager", return_value=risk),
        patch("src.trading.rule_execution.evaluate_correlation_gate", corr),
        patch(
            "src.trading.rule_execution.get_symbol_sector",
            side_effect=lambda market, s: sector_map.get(s, f"sec-{s}"),
        ),
        patch("src.trading.rule_execution.MAX_POSITIONS", 10),
        patch("src.trading.rule_execution.MAX_SECTOR_POSITIONS", max_sector),
        patch("src.trading.rule_execution.MAX_ORDERS_PER_RUN", 10),
        patch(
            "src.trading.rule_execution.get_ticker",
            side_effect=lambda market, symbol: f"{symbol}.T",
        ),
    ):
        return execute_rule_paper_trades(
            signals, "jp", trade_diff_sink=InMemoryTradeDiffSink(), broker=broker
        )


def _bought(broker: MagicMock) -> list[str]:
    return [
        c.kwargs["symbol"]
        for c in broker.send_order.call_args_list
        if c.kwargs["side"] == OrderSide.BUY
    ]


_NINE_HELD = [_long(str(1000 + i)) for i in range(9)]


def test_rule_path_unreached_buy_is_not_counted_in_position_cap():
    """保有9件＋今朝の届かなかった指値1件なら、取り消して position_count を9にし、新しく買う"""
    _insert("lim-7200", "7200")
    broker = _rule_broker(_NINE_HELD, _NOT_REACHED)

    result = _run_rule(broker, [{"symbol": "7300", "signal": 1, "price": 1000.0}])

    assert _status("lim-7200") == "cancelled"
    assert _bought(broker) == ["7300.T"]
    assert result["buy_orders"] == 1


def test_rule_path_unreached_buy_is_not_counted_in_sector_cap():
    """取り消した銘柄の業種は数えず、同じ業種の候補を買う"""
    _insert("lim-7200", "7200")
    broker = _rule_broker([], _NOT_REACHED)
    sectors = {"7200": "Auto", "7300": "Auto"}

    result = _run_rule(
        broker, [{"symbol": "7300", "signal": 1, "price": 1000.0}], max_sector=1, sectors=sectors
    )

    assert _bought(broker) == ["7300.T"]
    assert result["buy_orders"] == 1


def test_rule_path_unreached_buy_symbol_returns_to_candidates():
    """取り消した銘柄にルールの買いシグナルがあれば、買いを出す"""
    _insert("lim-7200", "7200")
    broker = _rule_broker(_NINE_HELD, _NOT_REACHED)

    result = _run_rule(broker, [{"symbol": "7200", "signal": 1, "price": 1000.0}])

    assert _status("lim-7200") == "cancelled"
    assert _bought(broker) == ["7200.T"]
    assert result["buy_orders"] == 1


def test_rule_path_reached_buy_is_still_counted():
    """届いた銘柄は約定待ちと数え、保有の上限と同じ銘柄の買い直しを止める"""
    _insert("lim-7200", "7200")
    broker = _rule_broker(_NINE_HELD, _REACHED)
    signals = [
        {"symbol": "7200", "signal": 1, "price": 1000.0},
        {"symbol": "7300", "signal": 1, "price": 1000.0},
    ]

    result = _run_rule(broker, signals)

    assert _status("lim-7200") == "pending"
    broker.cancel_order.assert_not_called()
    assert _bought(broker) == []
    assert result["buy_orders"] == 0
