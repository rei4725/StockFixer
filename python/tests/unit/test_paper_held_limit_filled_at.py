"""ユニットテスト: 据え置いた指値を前の日の引けた足で約定させたとき、filled_at を足の日で書く（#2999）

金曜の場中の足で据え置き、月曜の回に金曜の引けた足で約定した指値の filled_at は、判定した
月曜の時刻ではなく、金曜の東証の引け（15:30 JST = 06:30 UTC）にする。週の成績も金曜の週に入る。
今日の足で約定する注文は今までどおり CURRENT_TIMESTAMP で書く。
実 Postgres（conftest の `_isolate_db` でロールバック分離）を使う。
"""

from datetime import date, datetime
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.domain.ports import MarketDataPort
from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.trading.brokers.base import OrderSide, OrderType
from src.trading.brokers.paper import paper_broker
from src.trading.brokers.paper.paper_broker import PaperBroker
from src.trading.paper_equity import compute_weekly_results
from src.trading.paper_equity_loaders import _load_filled_orders
from src.utils.db._connection import _db_connection

_JST = ZoneInfo("Asia/Tokyo")
_LIMIT = 950.0
_INITIAL = 1_000_000.0


@pytest.fixture(autouse=True)
def _reset():
    with _db_connection() as con:
        con.execute("DELETE FROM paper_positions")
        con.execute("DELETE FROM paper_orders")
        con.execute("UPDATE paper_balance SET balance = 1000000.0")


def _clock(monkeypatch, now: datetime) -> None:
    monkeypatch.setattr(paper_broker, "_today_jst", lambda: now.date())
    monkeypatch.setattr(paper_broker, "_now_jst", lambda: now, raising=False)


def _bars(rows: list[tuple[str, float, float, float]]) -> pd.DataFrame:
    """(日付, 始値, 高値, 安値) の行から日足を作る（終値は始値と同じ）"""
    return pd.DataFrame(
        {
            "Open": [r[1] for r in rows],
            "High": [r[2] for r in rows],
            "Low": [r[3] for r in rows],
            "Close": [r[1] for r in rows],
        },
        index=pd.to_datetime([r[0] for r in rows]),
    )


def _broker(hist: pd.DataFrame) -> PaperBroker:
    market_data = MagicMock(spec=MarketDataPort)
    market_data.get_ohlcv.return_value = hist
    market_data.get_splits.return_value = pd.Series(
        [], index=pd.DatetimeIndex([]).tz_localize("Asia/Tokyo"), dtype=float
    )
    return PaperBroker(market_data_port=market_data, trade_diff_sink=InMemoryTradeDiffSink())


def _add_limit_buy() -> None:
    """金曜 2026-03-13 の 8:50 JST に出た、木曜のシグナルの買いの指値"""
    with _db_connection() as con:
        con.execute(
            "INSERT INTO paper_orders (order_id, market, predicted_at, symbol, side, qty, "
            "price, signal_price, order_type, status, created_at) "
            "VALUES ('lim', 'jp', '20260312_200000', '7203', %s, 100, %s, 960.0, %s, "
            "'pending', '2026-03-12 23:50:00')",
            [int(OrderSide.BUY), _LIMIT, int(OrderType.LIMIT)],
        )


def _filled_at() -> datetime:
    with _db_connection() as con:
        row = con.execute("SELECT status, filled_at FROM paper_orders WHERE order_id='lim'")
        status, filled_at = row.fetchone()
    assert status == "filled"
    return filled_at


def _fill_friday_bar_on_monday(monkeypatch) -> None:
    """金曜の場中の足で据え置き、月曜 9:05 の回に金曜の引けた足（安値 945）で 950 で約定させる"""
    _clock(monkeypatch, datetime(2026, 3, 13, 9, 25, tzinfo=_JST))
    _add_limit_buy()
    intraday = _bars([("2026-03-12", 990.0, 1000.0, 980.0), ("2026-03-13", 1000.0, 1005.0, 995.0)])
    assert _broker(intraday).settle_pending_orders() == []

    _clock(monkeypatch, datetime(2026, 3, 16, 9, 5, tzinfo=_JST))
    closed = _bars([("2026-03-12", 990.0, 1000.0, 980.0), ("2026-03-13", 1000.0, 1010.0, 945.0)])
    settled = _broker(closed).settle_pending_orders()
    assert [s["fill_price"] for s in settled] == [_LIMIT]


def test_held_limit_filled_on_previous_bar_is_dated_bar_close(monkeypatch):
    """月曜に金曜の引けた足で約定した指値の filled_at は、金曜の引け（06:30 UTC）"""
    _fill_friday_bar_on_monday(monkeypatch)
    filled_at = pd.Timestamp(_filled_at())
    if filled_at.tzinfo is not None:
        filled_at = filled_at.tz_convert("UTC").tz_localize(None)
    assert filled_at == pd.Timestamp("2026-03-13 06:30:00")


def test_held_limit_fill_counts_in_bar_week(monkeypatch):
    """その約定は金曜の週の fills に数え、950 から金曜の終値 1000 までの損益を金曜の週に入れる"""
    _fill_friday_bar_on_monday(monkeypatch)
    orders = _load_filled_orders()

    def price_loader(market, symbol):
        return pd.Series(1000.0, index=pd.bdate_range("2026-03-02", "2026-03-16"))

    def benchmark_fetcher(ticker, start, end):
        return {"ticker": ticker, "total_return": 0.0, "start": start, "end": end}

    result = compute_weekly_results(
        orders, price_loader, _INITIAL, date(2026, 3, 16), benchmark_fetcher
    )
    assert result["end"] == "2026-03-13"
    jp = result["markets"]["jp"]
    assert jp["fills"] == 1
    # 100 株 × (1000 − 950) = 5,000 円の評価益 → 1,005,000 / 1,000,000 − 1
    assert jp["weekly_return"] == pytest.approx(0.005)


def test_today_bar_fill_keeps_current_timestamp(monkeypatch):
    """今日の場中の足で届いた指値は、今までどおり判定した回の時刻（CURRENT_TIMESTAMP）で書く"""
    _clock(monkeypatch, datetime(2026, 3, 13, 9, 25, tzinfo=_JST))
    _add_limit_buy()
    hist = _bars([("2026-03-12", 990.0, 1000.0, 980.0), ("2026-03-13", 1000.0, 1005.0, 940.0)])
    assert [s["fill_price"] for s in _broker(hist).settle_pending_orders()] == [_LIMIT]
    with _db_connection() as con:
        gap = con.execute(
            "SELECT ABS(EXTRACT(EPOCH FROM (CAST(CURRENT_TIMESTAMP AS TIMESTAMP) - filled_at))) "
            "FROM paper_orders WHERE order_id='lim'"
        ).fetchone()[0]
    assert float(gap) < 60
