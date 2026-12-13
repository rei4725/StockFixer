"""ユニットテスト: 評価できない保有がある日は peak_balance を書き換えない（#3188）

空売りの含み損益が NaN の日は、その含み損を0とした総資産が実際より高く出る。
その値で dd_state の最高値を書くと、評価が戻った後も DD が大きく出続けるため、
評価できない保有が1つでもある日は書き換えを見送り、銘柄を WARNING に出す。
期待値はすべて手で数えた値である。
"""

import logging
from contextlib import contextmanager
from typing import Any
from unittest.mock import MagicMock

import pytest

from src.trading.brokers.base import BrokerBase
from src.trading.risk_manager import RiskManager

NAN = float("nan")
LOGGER = logging.getLogger(__name__)


class _FakeDdStateCon:
    """broker_name ごとの dd_state を辞書で持つ偽の接続。"""

    def __init__(self, rows: dict[str, float] | None = None) -> None:
        self.rows: dict[str, float] = dict(rows or {})
        self._last: tuple | None = None

    def execute(self, sql: str, params: list | None = None) -> "_FakeDdStateCon":
        params = params or []
        if sql.lstrip().startswith("SELECT"):
            (broker_name,) = params
            peak = self.rows.get(broker_name)
            self._last = None if peak is None else (peak,)
        elif sql.lstrip().startswith("INSERT"):
            broker_name, peak = params
            self.rows.setdefault(broker_name, peak)
        elif sql.lstrip().startswith("UPDATE"):
            peak, broker_name = params
            self.rows[broker_name] = peak
        return self

    def fetchone(self) -> tuple | None:
        return self._last


def _patch_db(monkeypatch: pytest.MonkeyPatch, con: _FakeDdStateCon) -> None:
    @contextmanager
    def fake_db():
        yield con

    monkeypatch.setattr("src.trading.risk_manager._db_connection", fake_db)


def _broker(
    balance: float,
    positions: list[dict[str, Any]] | None = None,
    shorts: list[dict[str, Any]] | None = None,
) -> MagicMock:
    broker = MagicMock(spec=BrokerBase)
    broker.broker_name = "paper"
    broker.get_balance.return_value = balance
    broker.get_positions.return_value = positions or []
    broker.get_short_positions.return_value = shorts or []
    return broker


def _short(symbol: str, pnl: float) -> dict[str, Any]:
    return {
        "symbol": symbol,
        "qty": 100,
        "avg_short_price": 1_000.0,
        "current_price": NAN if pnl != pnl else 1_000.0,
        "unrealized_pnl": pnl,
    }


_LONG = [{"symbol": "7203", "qty": 100, "avg_price": 2_000.0, "current_price": 2_500.0}]


def test_unvalued_short_does_not_raise_peak(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """含み損のある空売りが NaN の日、他の評価で総資産が peak を超えても書き換えない"""
    # 総資産（空売りを0とした値）= 800,000 + 100×2,500 = 1,050,000 > peak 1,000,000
    con = _FakeDdStateCon({"paper": 1_000_000.0})
    _patch_db(monkeypatch, con)
    broker = _broker(800_000.0, _LONG, [_short("9984", NAN)])
    with caplog.at_level(logging.WARNING, logger="src.trading.risk_manager"):
        RiskManager(broker).update_peak_balance()
    assert con.rows == {"paper": 1_000_000.0}
    skip_logs = [r.getMessage() for r in caplog.records if "peak_balance" in r.getMessage()]
    assert len(skip_logs) == 1
    assert "9984" in skip_logs[0]


def test_unvalued_short_does_not_insert_first_peak(monkeypatch: pytest.MonkeyPatch) -> None:
    """まだ行の無い broker でも、評価の欠けた総資産を最初の peak にしない"""
    con = _FakeDdStateCon()
    _patch_db(monkeypatch, con)
    broker = _broker(800_000.0, _LONG, [_short("9984", NAN)])
    RiskManager(broker).update_peak_balance()
    assert con.rows == {}


def test_unpriced_long_does_not_raise_peak(monkeypatch: pytest.MonkeyPatch) -> None:
    """買い持ちの現在値が取れない日も書き換えを見送る（評価できない保有が1つでもある日）"""
    con = _FakeDdStateCon({"paper": 1_000_000.0})
    _patch_db(monkeypatch, con)
    positions = _LONG + [{"symbol": "6758", "qty": 10, "avg_price": 1.0, "current_price": NAN}]
    RiskManager(_broker(800_000.0, positions)).update_peak_balance()
    assert con.rows == {"paper": 1_000_000.0}


def test_fully_valued_day_still_raises_peak(monkeypatch: pytest.MonkeyPatch) -> None:
    """全部の保有を評価できる日は今までどおり最高値を書く"""
    # 800,000 + 250,000 - 20,000 = 1,030,000
    con = _FakeDdStateCon({"paper": 1_000_000.0})
    _patch_db(monkeypatch, con)
    broker = _broker(800_000.0, _LONG, [_short("9984", -20_000.0)])
    RiskManager(broker).update_peak_balance()
    assert con.rows == {"paper": pytest.approx(1_030_000.0)}


def test_dd_ratio_unchanged_with_unvalued_short(monkeypatch: pytest.MonkeyPatch) -> None:
    """DD 率の計算は今のまま（評価できない空売りは数えない）"""
    # 総資産 = 800,000 + 250,000 = 1,050,000、peak 1,200,000 → 150,000 / 1,200,000
    con = _FakeDdStateCon({"paper": 1_200_000.0})
    _patch_db(monkeypatch, con)
    broker = _broker(800_000.0, _LONG, [_short("9984", NAN)])
    assert RiskManager(broker).get_current_dd_ratio() == pytest.approx(0.125)


def test_broker_positions_valuation_returns_unvalued_symbols() -> None:
    from src.trading.position_valuation import broker_positions_valuation

    positions = _LONG + [{"symbol": "6758", "qty": 10, "avg_price": 1.0, "current_price": NAN}]
    broker = _broker(0.0, positions, [_short("9984", NAN), _short("8306", -5_000.0)])
    value, unvalued = broker_positions_valuation(broker, LOGGER)
    # 250,000 - 5,000
    assert value == pytest.approx(245_000.0)
    assert unvalued == ["6758", "9984"]


def test_broker_positions_valuation_empty_when_all_valued() -> None:
    from src.trading.position_valuation import broker_positions_valuation

    broker = _broker(0.0, _LONG, [_short("8306", -5_000.0)])
    value, unvalued = broker_positions_valuation(broker, LOGGER)
    assert value == pytest.approx(245_000.0)
    assert unvalued == []
