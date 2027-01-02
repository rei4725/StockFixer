"""ユニットテスト: 締めの回の指値の引け待ちは、場中の足で指値未達のため据え置いた注文だけにする（#2307）

当日の行が無い・株価が取れないなどで pending に残った紙の指値は、データの欠けとして
「当日の行が無い」に数え、WARNING と知らせを出す。実 Postgres（conftest の `_isolate_db`）を使う。
"""

from datetime import datetime
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.domain.ports import MarketDataPort
from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.orchestration.jobs import settle_retry
from src.trading.brokers.base import OrderSide, OrderType
from src.trading.brokers.paper import paper_broker
from src.trading.brokers.paper.paper_broker import PaperBroker
from src.utils.db._connection import _db_connection

_JST = ZoneInfo("Asia/Tokyo")
_NOW = datetime(2026, 3, 16, 9, 55, tzinfo=_JST)
_SIGNAL_DAY_BAR = ("2026-03-13", 990.0, 1000.0, 980.0)
# 今日の場中の足。安値 995 は買いの指値 950 に届かない
_INTRADAY_BAR = ("2026-03-16", 1000.0, 1005.0, 995.0)


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    with _db_connection() as con:
        con.execute("DELETE FROM paper_positions")
        con.execute("DELETE FROM paper_orders")
        con.execute("UPDATE paper_balance SET balance = 1000000.0")
    monkeypatch.setattr(paper_broker, "_today_jst", lambda: _NOW.date())
    monkeypatch.setattr(paper_broker, "_now_jst", lambda: _NOW, raising=False)
    monkeypatch.setenv("AUTO_TRADE_MODE", "paper")


def _market_data(rows: list[tuple[str, float, float, float]]) -> MagicMock:
    market_data = MagicMock(spec=MarketDataPort)
    market_data.get_ohlcv.return_value = pd.DataFrame(
        {
            "Open": [r[1] for r in rows],
            "High": [r[2] for r in rows],
            "Low": [r[3] for r in rows],
            "Close": [r[1] for r in rows],
        },
        index=pd.to_datetime([r[0] for r in rows]),
    )
    market_data.get_splits.return_value = pd.Series(
        [], index=pd.DatetimeIndex([]).tz_localize("Asia/Tokyo"), dtype=float
    )
    return market_data


def _add_limit_buy(order_id: str = "lim") -> None:
    with _db_connection() as con:
        con.execute(
            "INSERT INTO paper_orders (order_id, market, predicted_at, symbol, side, qty, "
            "price, signal_price, order_type, status, created_at) "
            "VALUES (%s, 'jp', '20260313_200000', '7203', %s, 100, 950.0, 960.0, %s, "
            "'pending', '2026-03-15 23:50:00')",
            [order_id, int(OrderSide.BUY), int(OrderType.LIMIT)],
        )


def _run_final_retry(rows):
    """締めの回（9:55）を、実の約定の処理と DB の数えで流す"""
    with (
        patch(
            "src.infrastructure.yfinance_market_data_adapter.YFinanceMarketDataAdapter",
            return_value=_market_data(rows),
        ),
        patch(
            "src.infrastructure.persistence.trade_diff_repository.PostgresTradeDiffSink",
            return_value=InMemoryTradeDiffSink(),
        ),
        patch("src.reporting.discord.discord_utils.send_daily_settle_completion"),
        patch("src.reporting.discord.discord_utils.send_webhook_notification") as mock_notify,
        patch.object(settle_retry.logger, "warning") as mock_warning,
        patch.object(settle_retry.logger, "info") as mock_info,
    ):
        settle_retry.run_daily_settle_retry(now=_NOW)
    return mock_notify, mock_warning, mock_info


def test_limit_left_without_today_row_is_counted_missing():
    """当日の行が無いため残った紙の指値は、当日の行が無いに数え、WARNING と知らせを出す"""
    _add_limit_buy()
    notify, warning, _ = _run_final_retry([_SIGNAL_DAY_BAR])
    notify.assert_called_once()
    warning.assert_called_once()
    message = notify.call_args.args[1]
    assert "当日の行が無い 1 件" in message
    assert "指値の引け待ち 0 件" in message


def test_limit_held_on_intraday_bar_only_logs_info():
    """場中の足で指値未達のため据え置いた指値だけが残った回は、今までどおり INFO だけで返す"""
    _add_limit_buy()
    notify, warning, info = _run_final_retry([_SIGNAL_DAY_BAR, _INTRADAY_BAR])
    notify.assert_not_called()
    warning.assert_not_called()
    logged = " ".join(str(a) for c in info.call_args_list for a in c.args)
    assert "指値の引け待ち 1 件" in logged


def test_held_and_missing_limits_are_counted_apart():
    """引け待ちの指値と、株価が取れず残った指値が並ぶと、それぞれに1件ずつ数える"""
    _add_limit_buy("held")
    with _db_connection() as con:
        con.execute(
            "INSERT INTO paper_orders (order_id, market, predicted_at, symbol, side, qty, "
            "price, signal_price, order_type, status, created_at) "
            "VALUES ('empty', 'jp', '20260313_200000', '6758', %s, 100, 950.0, 960.0, %s, "
            "'pending', '2026-03-15 23:51:00')",
            [int(OrderSide.BUY), int(OrderType.LIMIT)],
        )
    full = _market_data([_SIGNAL_DAY_BAR, _INTRADAY_BAR]).get_ohlcv.return_value
    market_data = _market_data([_SIGNAL_DAY_BAR])
    market_data.get_ohlcv.side_effect = lambda ticker, _period, **_kwargs: (
        full if ticker == "7203.T" else pd.DataFrame()
    )
    with (
        patch(
            "src.infrastructure.yfinance_market_data_adapter.YFinanceMarketDataAdapter",
            return_value=market_data,
        ),
        patch(
            "src.infrastructure.persistence.trade_diff_repository.PostgresTradeDiffSink",
            return_value=InMemoryTradeDiffSink(),
        ),
        patch("src.reporting.discord.discord_utils.send_daily_settle_completion"),
        patch("src.reporting.discord.discord_utils.send_webhook_notification") as notify,
    ):
        settle_retry.run_daily_settle_retry(now=_NOW)
    notify.assert_called_once()
    message = notify.call_args.args[1]
    assert "当日の行が無い 1 件" in message
    assert "指値の引け待ち 1 件" in message


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        ([_SIGNAL_DAY_BAR, _INTRADAY_BAR], 1),  # 場中の足で指値未達
        ([_SIGNAL_DAY_BAR], 0),  # 当日の行が無い
        ([], 0),  # 株価が取れない
    ],
)
def test_broker_counts_only_intraday_held_limits(rows, expected):
    """PaperBroker は、場中の足で指値未達のため据え置いた件数だけを持つ"""
    _add_limit_buy()
    broker = PaperBroker(
        market_data_port=_market_data(rows), trade_diff_sink=InMemoryTradeDiffSink()
    )
    assert broker.settle_pending_orders() == []
    assert broker.last_settle_held_limit == expected
