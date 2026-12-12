"""ユニットテスト: 前の日の足で約定させた据え置きの指値の決済を、書いた回の後の窓で数える（#3123）

金曜（D）の場中の足で据え置いた決済の指値を、月曜（D+1）9:05 の回に金曜の引けた足で約定させると、
filled_at は金曜の引け（#2999）になる。その負けを、月曜 16:30 と火曜 8:50 の日次損失と連続損失に
入れる。同じ filled_at の決済が並ぶときは、連続損失の数が呼ぶたびに同じになる。
実 Postgres（conftest の `_isolate_db` でロールバック分離）を使う。
"""

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.domain.ports import MarketDataPort
from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.trading.brokers.base import BrokerBase, OrderSide, OrderType
from src.trading.brokers.paper import paper_broker
from src.trading.brokers.paper.paper_broker import PaperBroker
from src.trading.consecutive_losses import count_leading_losses, recent_paper_closed_pnls
from src.trading.risk_manager import RiskManager
from src.utils.db._connection import _db_connection

_JST = ZoneInfo("Asia/Tokyo")
_LIMIT = 950.0
_AVG = 1000.0
_LOSS = (_AVG - _LIMIT) * 100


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


def _fill_friday_sell_on_monday(monkeypatch) -> None:
    """平均 1000 円の 100 株を、金曜 8:50 に出た 950 円の売りの指値で、月曜 9:05 に金曜の足で決済する"""
    with _db_connection() as con:
        con.execute(
            "INSERT INTO paper_positions (symbol, qty, avg_price) VALUES ('7203', 100, %s)",
            [_AVG],
        )
        con.execute(
            "INSERT INTO paper_orders (order_id, market, predicted_at, symbol, side, qty, "
            "price, signal_price, order_type, status, created_at) "
            "VALUES ('lim', 'jp', '20260312_200000', '7203', %s, 100, %s, 940.0, %s, "
            "'pending', '2026-03-12 23:50:00')",
            [int(OrderSide.SELL), _LIMIT, int(OrderType.LIMIT)],
        )
    _clock(monkeypatch, datetime(2026, 3, 13, 9, 25, tzinfo=_JST))
    intraday = _bars([("2026-03-12", 940.0, 945.0, 930.0), ("2026-03-13", 940.0, 945.0, 935.0)])
    assert _broker(intraday).settle_pending_orders() == []

    _clock(monkeypatch, datetime(2026, 3, 16, 9, 5, tzinfo=_JST))
    closed = _bars([("2026-03-12", 940.0, 945.0, 930.0), ("2026-03-13", 940.0, 955.0, 935.0)])
    settled = _broker(closed).settle_pending_orders()
    assert [s["fill_price"] for s in settled] == [_LIMIT]


def _risk() -> RiskManager:
    broker = MagicMock(spec=BrokerBase)
    broker.broker_name = "paper"
    return RiskManager(broker)


def _gate_counts(now_jst: datetime) -> tuple[float | None, int | None]:
    risk = _risk()
    now_utc = now_jst.astimezone(timezone.utc)
    with patch("src.trading.daily_loss_window._utc_now", return_value=now_utc):
        return risk._get_daily_realized_loss(), risk._get_consecutive_losses()


def test_held_limit_sell_loss_counts_in_next_windows(monkeypatch):
    """月曜 16:30 と火曜 8:50 の日次損失と連続損失に、金曜の足で約定させた負けが入る"""
    _fill_friday_sell_on_monday(monkeypatch)
    for now in (
        datetime(2026, 3, 16, 16, 30, tzinfo=_JST),
        datetime(2026, 3, 17, 8, 50, tzinfo=_JST),
    ):
        loss, streak = _gate_counts(now)
        assert (now, loss, streak) == (now, pytest.approx(_LOSS), 1)


def test_held_limit_sell_loss_leaves_window_of_2234(monkeypatch):
    """火曜 16:30 の窓（当日の 0:00 JST から）には、月曜に書いた負けを入れない（#2234 のまま）"""
    _fill_friday_sell_on_monday(monkeypatch)
    loss, streak = _gate_counts(datetime(2026, 3, 17, 16, 30, tzinfo=_JST))
    assert (loss, streak) == (0.0, 0)


def test_held_limit_sell_keeps_bar_day_filled_at(monkeypatch):
    """filled_at は金曜の引け（06:30 UTC）のまま（#2999）"""
    _fill_friday_sell_on_monday(monkeypatch)
    with _db_connection() as con:
        filled_at = con.execute("SELECT filled_at FROM paper_orders WHERE order_id='lim'")
        value = pd.Timestamp(filled_at.fetchone()[0])
    if value.tzinfo is not None:
        value = value.tz_convert("UTC").tz_localize(None)
    assert value == pd.Timestamp("2026-03-13 06:30:00")


def test_same_filled_at_closes_have_fixed_order():
    """同じ filled_at の決済は order_id の新しい順に並べ、連続損失の数が呼ぶたびに同じになる"""
    same = datetime(2026, 3, 13, 6, 30)
    with _db_connection() as con:
        for order_id, pnl in (("c-loss", -100.0), ("a-loss", -200.0), ("b-win", 300.0)):
            con.execute(
                "INSERT INTO paper_orders (order_id, market, symbol, side, qty, price, "
                "order_type, status, realized_pnl, filled_at) "
                "VALUES (%s, 'jp', '7203', %s, 100, 0.0, 1, 'filled', %s, %s)",
                [order_id, int(OrderSide.SELL), pnl, same],
            )
        start = datetime(2026, 3, 12)
        runs = [recent_paper_closed_pnls(con, start, 10) for _ in range(5)]
    assert all(r == runs[0] for r in runs)
    # order_id の新しい順: c-loss・b-win・a-loss → 直近の負けは1回
    assert [pnl for (pnl,) in runs[0]] == [-100.0, 300.0, -200.0]
    assert count_leading_losses(runs[0]) == 1
