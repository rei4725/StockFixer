"""#2876: 紙の約定の回の、注文ごとの行き先と理由を results/settle に残すテスト

実 Postgres（conftest の `_isolate_db` でロールバック分離）の paper_orders に注文を入れ、
settle_pending_orders の内訳と、run_daily_settle_orders が書く回の JSON を見る。
"""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.domain.ports import MarketDataPort
from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.orchestration.jobs.settle_record import write_settle_record
from src.trading.brokers.paper import paper_broker
from src.trading.brokers.paper.paper_broker import PaperBroker
from src.trading.brokers.paper.settle_outcome import SettleOutcome
from src.utils.db import _connection

_JST = ZoneInfo("Asia/Tokyo")
_TODAY = date(2026, 3, 10)
_NOW = datetime(2026, 3, 10, 9, 5, tzinfo=_JST)
_OPEN = 1000.0
_REC = "src.orchestration.jobs.settle_record"
_BROKER_CLS = "src.trading.brokers.paper.paper_broker.PaperBroker"


@pytest.fixture(autouse=True)
def _setup(monkeypatch):
    monkeypatch.setattr(paper_broker, "_today_jst", lambda: _TODAY)
    monkeypatch.setattr(paper_broker, "_now_jst", lambda: _NOW)
    with _connection._db_connection() as con:
        con.execute("DELETE FROM paper_positions")
        con.execute("DELETE FROM paper_orders")
        con.execute("UPDATE paper_balance SET balance = 1000000.0")


@pytest.fixture
def record_dir(tmp_path, monkeypatch) -> Path:
    out = tmp_path / "settle"
    monkeypatch.setattr(f"{_REC}.get_settle_record_dir", lambda: str(out))
    return out


def _only_record(record_dir: Path) -> dict:
    files = sorted(record_dir.glob("*.json"))
    assert len(files) == 1
    return json.loads(files[0].read_text(encoding="utf-8"))


def _bar(day: str) -> pd.DataFrame:
    return pd.DataFrame(
        {"Open": [_OPEN], "High": [_OPEN * 1.02], "Low": [_OPEN * 0.98], "Close": [_OPEN]},
        index=pd.to_datetime([day]),
    )


def _ohlcv(ticker: str, period: str, auto_adjust: bool = True) -> pd.DataFrame:
    if ticker == "9999.T":
        raise RuntimeError("yfinance down")
    if ticker == "6753.T":
        return _bar("2026-03-09")  # 今日の行がまだ無い
    return _bar("2026-03-10")


def _broker() -> PaperBroker:
    market_data = MagicMock(spec=MarketDataPort)
    market_data.get_ohlcv.side_effect = _ohlcv
    market_data.get_splits.return_value = pd.Series(
        [], index=pd.DatetimeIndex([]).tz_localize("Asia/Tokyo"), dtype=float
    )
    return PaperBroker(market_data_port=market_data, trade_diff_sink=InMemoryTradeDiffSink())


def _add_order(
    order_id: str,
    symbol: str,
    qty: int = 100,
    price: float = 0.0,
    order_type: int = 10,
    market: str = "jp",
    minute: int = 0,
) -> None:
    with _connection._db_connection() as con:
        con.execute(
            "INSERT INTO paper_orders (order_id, market, predicted_at, symbol, side, qty, price, "
            "order_type, status, created_at) "
            "VALUES (%s, %s, NULL, %s, 1, %s, %s, %s, 'pending', %s)",
            [order_id, market, symbol, qty, price, order_type, f"2026-03-09 07:{minute:02d}:00"],
        )


def _add_mixed_orders() -> None:
    """約定・引け待ち・今日の行が無い・失効・現金不足・例外を1件ずつ"""
    _add_order("o_fill", "7203", minute=0)
    _add_order("o_held", "6758", price=500.0, order_type=20, minute=1)
    _add_order("o_nobar", "6753", minute=2)
    _add_order("o_exp", "8306", price=500.0, order_type=20, market="us", minute=3)
    _add_order("o_cash", "9984", qty=10_000_000, minute=4)
    _add_order("o_err", "9999", minute=5)


_EXPECTED = {
    "o_fill": ("7203", "filled"),
    "o_held": ("6758", "held_limit"),
    "o_nobar": ("6753", "held_no_bar"),
    "o_exp": ("8306", "expired"),
    "o_cash": ("9984", "rejected_cash"),
    "o_err": ("9999", "error"),
}


def test_settle_keeps_outcome_per_order_and_existing_counts():
    """内訳は注文ごとに1行で、settled・例外・引け待ちの件数は今までと同じ"""
    _add_mixed_orders()
    broker = _broker()

    settled = broker.settle_pending_orders()

    assert [s["order_id"] for s in settled] == ["o_fill"]
    assert broker.last_settle_errors == 1
    assert broker.last_settle_held_limit == 1
    got = {o.order_id: (o.symbol, o.outcome) for o in broker.last_settle_outcomes}
    assert got == _EXPECTED
    assert len(broker.last_settle_outcomes) == 6
    assert all(o.side == 1 and o.reason for o in broker.last_settle_outcomes)


def _run_daily(broker: PaperBroker) -> int:
    from src.orchestration.jobs import daily

    with (
        patch.dict("os.environ", {"AUTO_TRADE_MODE": "paper"}),
        patch(_BROKER_CLS, return_value=broker),
        patch("src.infrastructure.yfinance_market_data_adapter.YFinanceMarketDataAdapter"),
        patch("src.infrastructure.persistence.trade_diff_repository.PostgresTradeDiffSink"),
        patch("src.reporting.discord.discord_utils.send_daily_settle_completion"),
        patch("src.reporting.discord.discord_utils.send_webhook_notification"),
    ):
        return daily.run_daily_settle_orders()


def test_daily_settle_writes_one_row_per_order(record_dir):
    """回の JSON に、注文ごとの行き先と理由が order_id・symbol・side とともに1行ずつ出る"""
    _add_mixed_orders()

    assert _run_daily(_broker()) == 1

    rec = _only_record(record_dir)
    rows = {r["order_id"]: r for r in rec["orders"]}
    assert len(rec["orders"]) == 6
    assert {k: (r["symbol"], r["outcome"]) for k, r in rows.items()} == _EXPECTED
    assert all(r["side"] == 1 and r["reason"] for r in rec["orders"])
    assert "今日の行が未取得" in rows["o_nobar"]["reason"]
    assert "yfinance down" in rows["o_err"]["reason"]
    assert rec["counts"]["filled"] == 1
    assert rec["counts"]["error"] == 1
    assert rec["error"] is None
    assert rec["recorded_at"]


def test_daily_settle_survives_record_write_failure(record_dir):
    """記録の書き出しが落ちても、返り値は同じで例外を外に出さない"""
    _add_mixed_orders()

    with (
        patch(f"{_REC}.write_json_atomic", side_effect=OSError("disk full")),
        patch(f"{_REC}.logger") as rec_logger,
    ):
        assert _run_daily(_broker()) == 1

    assert rec_logger.error.called
    assert not list(record_dir.glob("*.json"))
    with _connection._db_connection() as con:
        status = con.execute("SELECT status FROM paper_orders WHERE order_id='o_fill'").fetchone()
    assert status[0] == "filled"


def test_daily_settle_failure_keeps_exception_when_record_fails(record_dir):
    """約定の処理ごと落ちた回は、記録が書けなくても同じ例外を外に出す"""
    broker = MagicMock()
    broker.settle_pending_orders.side_effect = RuntimeError("db down")

    with patch(f"{_REC}.write_json_atomic", side_effect=OSError("disk full")):
        with pytest.raises(RuntimeError, match="db down"):
            _run_daily(broker)
    assert not list(record_dir.glob("*.json"))


def test_daily_settle_failure_records_error(record_dir):
    broker = MagicMock()
    broker.settle_pending_orders.side_effect = RuntimeError("db down")

    with pytest.raises(RuntimeError, match="db down"):
        _run_daily(broker)

    rec = _only_record(record_dir)
    assert rec["error"] == "db down"
    assert rec["orders"] is None


def test_record_file_name_keeps_two_runs_of_same_day(tmp_path):
    rows = [SettleOutcome("o1", "7203", 1, "held_no_bar", "今日の行が未取得")]
    first = write_settle_record(
        rows, out_dir=str(tmp_path), now=datetime(2026, 12, 2, 0, 5, tzinfo=timezone.utc)
    )
    second = write_settle_record(
        rows, out_dir=str(tmp_path), now=datetime(2026, 12, 2, 0, 15, tzinfo=timezone.utc)
    )

    assert first is not None and second is not None
    assert first != second
    assert Path(first).name.startswith("2026-12-02_0905")
    assert len(list(tmp_path.glob("*.json"))) == 2


def test_record_skips_non_list_outcomes(tmp_path):
    """内訳が list でない（約定の処理を差し替えた）回は書かず、例外も出さない"""
    assert write_settle_record(MagicMock(), out_dir=str(tmp_path)) is None
    assert not list(tmp_path.glob("*.json"))
