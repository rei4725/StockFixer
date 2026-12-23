"""corr_exits.pending_market_exits を直に呼び、枝を1つずつ確かめる（#3847）。"""

from unittest.mock import MagicMock

from src.trading.execution.corr_exits import pending_market_exits
from src.trading.execution.pending import PendingExits


def _broker(positions: list[dict] | None = None, name: str = "paper") -> MagicMock:
    broker = MagicMock()
    broker.broker_name = name
    broker.get_positions.return_value = positions or []
    return broker


def test_non_paper_broker_returns_empty_without_reading_positions() -> None:
    broker = _broker([{"symbol": "7203", "qty": 100}], name="kabu_station")
    pending = PendingExits(market_sell_qty={"7203": 100})

    assert pending_market_exits(broker, pending) == set()
    broker.get_positions.assert_not_called()


def test_non_pending_exits_value_returns_empty() -> None:
    broker = _broker([{"symbol": "7203", "qty": 100}])

    assert pending_market_exits(broker, {"market_sell_qty": {"7203": 100}}) == set()
    assert pending_market_exits(broker, None) == set()
    broker.get_positions.assert_not_called()


def test_no_market_sells_returns_empty_without_reading_positions() -> None:
    broker = _broker([{"symbol": "7203", "qty": 100}])
    pending = PendingExits(sells=frozenset({"7203"}))

    assert pending_market_exits(broker, pending) == set()
    broker.get_positions.assert_not_called()


def test_positions_read_error_returns_empty() -> None:
    broker = _broker()
    broker.get_positions.side_effect = RuntimeError("db down")
    pending = PendingExits(market_sell_qty={"7203": 100})

    assert pending_market_exits(broker, pending) == set()
    broker.get_positions.assert_called_once()


def test_symbol_with_dot_t_suffix_is_matched_without_suffix() -> None:
    broker = _broker([{"symbol": "7203.T", "qty": 100}])
    pending = PendingExits(market_sell_qty={"7203": 100})

    assert pending_market_exits(broker, pending) == {"7203"}


def test_hold_qty_is_subtracted_before_comparing() -> None:
    # 拘束の無い株は 100 - 40 = 60 株。成行の 60 株で全株に付く
    broker = _broker([{"symbol": "7203", "qty": 100, "hold_qty": 40}])

    assert pending_market_exits(broker, PendingExits(market_sell_qty={"7203": 60})) == {"7203"}
    assert pending_market_exits(broker, PendingExits(market_sell_qty={"7203": 59})) == set()


def test_zero_sellable_position_is_not_excluded() -> None:
    broker = _broker(
        [
            {"symbol": "7203", "qty": 0},
            {"symbol": "6758", "qty": 100, "hold_qty": 100},
        ]
    )
    pending = PendingExits(market_sell_qty={"7203": 100, "6758": 100})

    assert pending_market_exits(broker, pending) == set()


def test_partial_market_sell_is_not_excluded() -> None:
    broker = _broker(
        [
            {"symbol": "7203", "qty": 100},
            {"symbol": "6758", "qty": 200},
            {"symbol": "9984", "qty": 50},
        ]
    )
    pending = PendingExits(market_sell_qty={"7203": 99, "6758": 200, "9984": 80})

    assert pending_market_exits(broker, pending) == {"6758", "9984"}
