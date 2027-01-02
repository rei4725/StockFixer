"""8:50 の記録に、相関ゲートと業種の枠から外した保有を 16:30 と同じ鍵で写す（#3945）。

同じ回に成行で全株を売った保有は correlation_excluded_sells、全株に約定待ちの成行 SELL が
付いた紙の保有は correlation_excluded_pending_sells に、銘柄の順で入る。指値の売りは外さない
ので載せない（#3862）。相関ゲートを評価しなかった朝は null にし、外さなかった朝の [] と分ける。
"""

import json
import logging
from datetime import datetime
from typing import Any
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.trading.brokers.base import BrokerError, OrderSide, OrderType
from src.trading.execution.stats import _new_stats

from .test_order_corr_gate_pending import _make_broker, _row, _run, _sent
from .test_order_corr_gate_pending_market_sells import (
    _LIMIT,
    _MARKET,
    _order,
    _pending_rows,
    _positions,
)

_NOW = datetime(2026, 12, 31, 8, 50, tzinfo=ZoneInfo("Asia/Tokyo"))
_SELLS = "correlation_excluded_sells"
_PENDING = "correlation_excluded_pending_sells"
_LOG_HEAD = "相関ゲートから外す保有"
_GATE = "src.trading.execution.runner.evaluate_correlation_gate"


def _returns(symbols: list[str], market: str, window: int) -> pd.DataFrame:
    """銘柄ごとに少しずつ違う値動きのリターン（相関の値はこのテストで問わない）"""
    days = np.arange(20)
    return pd.DataFrame(
        {s: np.where((days + i) % (i + 2) == 0, 0.01, -0.01) for i, s in enumerate(symbols)}
    )


@pytest.fixture(name="read_record")
def _read_record(tmp_path):
    """記録を tmp_path に書かせ、読む関数を返す"""
    with (
        patch("src.trading.execution.gate_record.get_results_dir", return_value=str(tmp_path)),
        patch("src.trading.execution.gate_record.now_jst", return_value=_NOW),
        patch("src.trading.correlation_risk._load_recent_returns", side_effect=_returns),
    ):
        yield lambda: json.loads(
            (tmp_path / "orders" / "2026-12-31.json").read_text(encoding="utf-8")
        )


def _choose(sell_type: OrderType = OrderType.MARKET) -> Any:
    """売りの注文の種類を選ぶ差し替え（買いは成行）"""

    def choose(**kw: Any) -> tuple[OrderType, float, str, str]:
        if kw["side"] == OrderSide.SELL and sell_type == OrderType.LIMIT:
            return OrderType.LIMIT, 995.0, "low_volume", "open"
        return OrderType.MARKET, 0.0, "market", "open"

    return patch("src.trading.execution.runner._choose_order_params", side_effect=choose)


def _excluded_logs(caplog) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.INFO and _LOG_HEAD in r.getMessage()
    ]


def test_sold_and_pending_holdings_in_separate_lists(read_record, caplog):
    """同じ回の成行の全株の売り（9003・9000）と約定待ちの成行 SELL（9001）を別の欄に書く"""
    broker = _make_broker(_positions("9003", "9001", "9000", "9002"))
    predictions = pd.DataFrame(
        [_row("9003", -0.04), _row("9000", -0.03), _row("9002", 0.0), _row("7200", 0.03)]
    )
    with caplog.at_level(logging.INFO), _pending_rows([_order("9001", "h1", _MARKET, 100)]):
        _run(broker, predictions, _choose())
    record = read_record()
    assert record[_SELLS] == ["9000", "9003"]  # 売った順でなく銘柄の順
    assert record[_PENDING] == ["9001"]
    assert record["correlation_symbols"] == ["9002"]
    assert ("7200", OrderSide.BUY) in _sent(broker)
    logs = _excluded_logs(caplog)
    assert len(logs) == 1
    assert "売り=['9000', '9003']" in logs[0]
    assert "約定待ちの成行の売り=['9001']" in logs[0]


def test_limit_sells_are_not_listed(read_record, caplog):
    """指値で売った 9000 と、指値の SELL が約定待ちの 9001 は外さないので載せない（#3862）"""
    broker = _make_broker(_positions("9000", "9001"))
    predictions = pd.DataFrame([_row("9000", -0.03), _row("9001", 0.0)])
    with caplog.at_level(logging.INFO), _pending_rows([_order("9001", "l1", _LIMIT, 100)]):
        _run(broker, predictions, _choose(OrderType.LIMIT))
    assert _sent(broker) == [("9000", OrderSide.SELL)]
    record = read_record()
    assert record[_SELLS] == []  # 評価したが外さなかった朝は null でなく []
    assert record[_PENDING] == []
    assert record["correlation_symbols"] == ["9000", "9001"]
    assert not _excluded_logs(caplog)


def test_sl_sell_of_this_run_is_not_listed_as_pending(read_record):
    """この回の SL の売りは約定待ちの読み取りにも現れるが、同じ回の売りの欄にだけ載せる"""
    positions = _positions("9000", "9001")
    positions[0]["current_price"] = 900.0
    broker = _make_broker(positions)
    placed: list[tuple[Any, ...]] = []  # 送った売りが paper_orders の行になる

    def send(symbol: str, side: OrderSide, qty: int, **_: Any) -> dict[str, str]:
        placed.append(_order(symbol, "sl1", _MARKET, qty))
        return {"order_id": "sl1", "status": "pending"}

    broker.send_order.side_effect = send
    with _pending_rows(placed):
        _run(broker, pd.DataFrame([_row("9001", 0.0)]), _choose())
    record = read_record()
    assert record[_SELLS] == ["9000"]
    assert record[_PENDING] == []
    assert record["correlation_symbols"] == ["9001"]


def test_initial_values_are_none():
    stats = _new_stats()
    assert stats["correlation_excluded_sells"] is None
    assert stats["correlation_excluded_pending_sells"] is None


@pytest.mark.parametrize("case", ["token", "no_predictions", "pending_buys", "gate_error"])
def test_null_when_gate_not_evaluated(read_record, caplog, case):
    """相関ゲートを評価しなかった朝は、売りや約定待ちの SELL があっても両方 null"""
    broker = _make_broker(_positions("9000", "9001", "9002"))
    predictions = pd.DataFrame([_row("9000", -0.03), _row("9002", 0.0)])
    corr_patch = _choose()
    if case == "token":
        broker.get_token.side_effect = BrokerError("no token")
    elif case == "no_predictions":
        predictions = pd.DataFrame()
    elif case == "pending_buys":
        broker.get_pending_buy_symbols = MagicMock(side_effect=RuntimeError("db down"))
    else:
        corr_patch = patch(_GATE, side_effect=RuntimeError("returns down"))
    with caplog.at_level(logging.INFO), _pending_rows([_order("9001", "h1", _MARKET, 100)]):
        if case in ("pending_buys", "gate_error"):
            with pytest.raises(RuntimeError):
                _run(broker, predictions, corr_patch)
            assert ("9000", OrderSide.SELL) in _sent(broker)  # 決済は出ている
        else:
            _run(broker, predictions, corr_patch)
    record = read_record()
    assert record[_SELLS] is None
    assert record[_PENDING] is None
    assert record["correlation_symbols"] is None
    assert not _excluded_logs(caplog)
