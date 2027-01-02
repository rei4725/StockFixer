"""権利落ちの朝の据え置きの指値は、配当で調整しない前の日の足で判定する（Issue #3955）

本物の YFinanceMarketDataAdapter と yf_client を通し、yf.download だけを差し替える。
auto_adjust=True なら配当の分だけ前の日の足が低く直った足、False なら生の足を返すので、
アダプターから約定が読む足まで auto_adjust=False が渡ることも一緒に確かめる。
"""

from datetime import date, datetime
from typing import Any
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.infrastructure.in_memory import InMemoryMarketDataAdapter, InMemoryTradeDiffSink
from src.infrastructure.yfinance_market_data_adapter import YFinanceMarketDataAdapter
from src.trading.allocation_strategy.split_check import holding_split_factor
from src.trading.brokers.base import OrderSide, OrderType
from src.trading.brokers.paper import paper_broker
from src.trading.brokers.paper.paper_broker import PaperBroker
from src.trading.brokers.paper.split_adjust import pending_split_after
from src.trading.execution import limit_reach, params
from src.trading.regime_leverage_strategy.split_adjust import _OnceMarketData, split_factor_reader
from src.utils.db._connection import _db_connection

_JST = ZoneInfo("Asia/Tokyo")
_EX_MORNING = datetime(2026, 3, 17, 9, 5, tzinfo=_JST)  # 権利落ちの日の 9:05
_PREDICTED = "20260313_200000"
_CREATED = "2026-03-15 23:50:00"  # 権利付きの最後の日（3-16）の 8:50 JST。tz 無しの UTC
_DIVIDEND_FACTOR = 0.985  # 配当 1.5%
_INDEX = pd.to_datetime(["2026-03-13", "2026-03-16", "2026-03-17"])


def _raw_bars() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Open": [985.0, 990.0, 975.0],
            "High": [995.0, 1010.0, 980.0],
            "Low": [975.0, 960.0, 970.0],
            "Close": [985.0, 1000.0, 975.0],
            "Volume": [1000.0, 1000.0, 100.0],
        },
        index=_INDEX,
    )


def _adjusted_bars() -> pd.DataFrame:
    """権利落ちの日より前の四本値だけが、配当の分だけ低く直った足"""
    bars = _raw_bars()
    bars.loc[bars.index[:2], ["Open", "High", "Low", "Close"]] *= _DIVIDEND_FACTOR
    return bars


@pytest.fixture(name="downloads")
def _downloads(monkeypatch):
    """yf.download を差し替え、(銘柄, 期間, auto_adjust) の呼び出しを残す"""
    calls: list[tuple[str, str, bool]] = []

    def download(ticker: str, *, auto_adjust: bool, period: str, **_kwargs: Any) -> pd.DataFrame:
        calls.append((ticker, period, auto_adjust))
        if auto_adjust:
            return _adjusted_bars()
        return _raw_bars().assign(**{"Adj Close": _adjusted_bars()["Close"]})

    monkeypatch.setattr("src.market_data.yf_client.yf.download", download)
    monkeypatch.setattr(
        YFinanceMarketDataAdapter,
        "get_splits",
        lambda _self, _symbol: pd.Series([], index=pd.DatetimeIndex([], tz=_JST), dtype=float),
    )
    monkeypatch.setattr(paper_broker, "_today_jst", _EX_MORNING.date)
    monkeypatch.setattr(paper_broker, "_now_jst", lambda: _EX_MORNING)
    return calls


@pytest.fixture(autouse=True)
def _reset():
    with _db_connection() as con:
        con.execute("DELETE FROM paper_positions")
        con.execute("DELETE FROM paper_orders")
        con.execute("UPDATE paper_balance SET balance = 1000000.0")


def _broker() -> PaperBroker:
    return PaperBroker(
        market_data_port=YFinanceMarketDataAdapter(), trade_diff_sink=InMemoryTradeDiffSink()
    )


def _add_held_limit(side: OrderSide, limit: float) -> None:
    with _db_connection() as con:
        if side == OrderSide.SELL:
            con.execute(
                "INSERT INTO paper_positions (symbol, qty, avg_price, updated_at) "
                "VALUES ('7203', 100, 950.0, '2026-03-02 01:00:00')"
            )
        con.execute(
            "INSERT INTO paper_orders (order_id, market, predicted_at, symbol, side, qty, "
            "price, signal_price, order_type, status, created_at) "
            "VALUES ('lim', 'jp', %s, '7203', %s, 100, %s, 985.0, %s, 'pending', %s)",
            [_PREDICTED, int(side), limit, int(OrderType.LIMIT), _CREATED],
        )


def _status() -> str:
    with _db_connection() as con:
        row = con.execute("SELECT status FROM paper_orders WHERE order_id='lim'").fetchone()
    return str(row[0])


def _reached(broker: PaperBroker, side: OrderSide, limit: float) -> bool:
    return broker.held_limit_reached(
        "7203", int(side), limit, "jp", _PREDICTED, _CREATED, require_closed_bar=True
    )


def test_held_sell_fills_when_raw_high_reached(downloads):
    """生の高値 1010 は売りの指値 1000 に届き、調整した高値 994.85 は届かない"""
    _add_held_limit(OrderSide.SELL, 1000.0)
    broker = _broker()
    assert _reached(broker, OrderSide.SELL, 1000.0) is True
    assert [s["fill_price"] for s in broker.settle_pending_orders()] == [1000.0]
    assert _status() == "filled"


def test_held_buy_expires_when_raw_low_not_reached(downloads):
    """生の安値 960 は買いの指値 950 に届かず、調整した安値 945.6 は届く"""
    _add_held_limit(OrderSide.BUY, 950.0)
    broker = _broker()
    assert _reached(broker, OrderSide.BUY, 950.0) is False
    assert broker.settle_pending_orders() == []
    assert _status() == "expired"


def test_only_settle_and_held_check_download_raw_bars(downloads):
    """約定と据え置きの確かめの 5d だけが調整なしで、分割の段差を見る足は調整ありのまま"""
    _add_held_limit(OrderSide.SELL, 1000.0)
    broker = _broker()
    _reached(broker, OrderSide.SELL, 1000.0)
    broker.settle_pending_orders()
    by_period = {(period, adjusted) for _ticker, period, adjusted in downloads}
    assert by_period == {("5d", False), ("14d", True)}


def _call_limit_reach(port: YFinanceMarketDataAdapter) -> None:
    row = ("lim", _PREDICTED, 1000.0, _CREATED)
    with patch.object(limit_reach, "_read_orders", return_value=[row]):
        limit_reach._all_unreached("7203", ["lim"], port)


@pytest.mark.parametrize(
    "call",
    [
        lambda port: holding_split_factor(port, "SPY", date(2026, 3, 2)),
        lambda port: split_factor_reader(port, "SPY")(date(2026, 3, 2)),
        lambda port: PaperBroker(port, InMemoryTradeDiffSink())._latest_close("7203"),
        lambda port: params._load_execution_metrics("jp", "7203", port),
        _call_limit_reach,
        lambda port: pending_split_after(port, "7203", date(2026, 3, 2)),
    ],
    ids=["allocation", "regime_leverage", "latest_close", "params", "limit_reach", "split_adjust"],
)
def test_other_readers_keep_adjusted_bars(downloads, call):
    """共用の get_ohlcv を読むほかの道が受け取る足は、今までどおり調整ありのまま"""
    received: list[pd.DataFrame] = []
    original = YFinanceMarketDataAdapter.get_ohlcv

    def spy(self, *args: Any, **kwargs: Any) -> pd.DataFrame:
        received.append(original(self, *args, **kwargs))
        return received[-1]

    with patch.object(YFinanceMarketDataAdapter, "get_ohlcv", spy):
        call(YFinanceMarketDataAdapter())
    assert downloads and all(adjusted is True for _t, _p, adjusted in downloads)
    for bars in received:
        pd.testing.assert_frame_equal(bars, _adjusted_bars())


def test_once_wrapper_keeps_raw_and_adjusted_apart(downloads):
    """1回だけ読む包みは、調整の有無を別の控えにし、同じ読みは1回で済ませる"""
    once = _OnceMarketData(YFinanceMarketDataAdapter())
    for _ in range(2):
        assert once.get_ohlcv("7203.T", "5d")["High"].iloc[1] == pytest.approx(994.85)
        assert once.get_ohlcv("7203.T", "5d", auto_adjust=False)["High"].iloc[1] == 1010.0
    assert downloads == [("7203.T", "5d", True), ("7203.T", "5d", False)]


def test_in_memory_adapter_returns_raw_bars_when_set():
    """調整なしの足を仕込めばそれを返し、仕込まなければ同じ足を返す"""
    port = InMemoryMarketDataAdapter()
    port.set_ohlcv_data("7203.T", _adjusted_bars())
    pd.testing.assert_frame_equal(
        port.get_ohlcv("7203.T", "5d", auto_adjust=False), _adjusted_bars()
    )
    port.set_ohlcv_data("7203.T", _adjusted_bars(), raw=_raw_bars())
    pd.testing.assert_frame_equal(port.get_ohlcv("7203.T", "5d", auto_adjust=False), _raw_bars())
    pd.testing.assert_frame_equal(port.get_ohlcv("7203.T", "5d"), _adjusted_bars())
