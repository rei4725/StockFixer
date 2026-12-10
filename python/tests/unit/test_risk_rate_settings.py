"""
日次損失の率と1銘柄の上限の率の、悪い値の扱い（#2274）。

- MAX_POSITION_RATE は nan・inf・0 以下・1 を超える値を、Settings を作る時（起動時）に落とす
- MAX_DAILY_LOSS_RATE の nan・inf・1 以上は、settings の値ではなくコードの既定 0.02 に戻す
"""

import math
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from config.settings import Settings
from src.trading.brokers.base import BrokerBase
from src.trading.risk_manager import RiskManager

BAD_RATES = ("nan", "inf", "1", "2")


@pytest.fixture(autouse=True)
def _no_real_vix_fetch():
    with patch("yfinance.Ticker", side_effect=RuntimeError("unit テストでは ^VIX を読まない")):
        yield


def _env(monkeypatch: pytest.MonkeyPatch, **values: str) -> None:
    monkeypatch.setenv("DISABLE_DAILY_LOSS_GUARD", "")
    for key, value in values.items():
        monkeypatch.setenv(key, value)


def test_settings_start_with_default_values(monkeypatch: pytest.MonkeyPatch) -> None:
    """既定のままで起動が通り、既定の値を持つ。"""
    monkeypatch.delenv("MAX_POSITION_RATE", raising=False)
    monkeypatch.delenv("MAX_DAILY_LOSS_RATE", raising=False)
    s = Settings(_env_file=None)
    assert s.MAX_POSITION_RATE == 0.10
    assert s.MAX_DAILY_LOSS_RATE == 0.02


@pytest.mark.parametrize("raw", ["0.10", "0.5", "1"])
def test_position_rate_in_range_is_accepted(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("MAX_POSITION_RATE", raw)
    assert Settings(_env_file=None).MAX_POSITION_RATE == float(raw)


@pytest.mark.parametrize("raw", ["nan", "inf", "-inf", "1.5", "2", "0", "-0.1"])
def test_bad_position_rate_fails_at_startup(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("MAX_POSITION_RATE", raw)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize("raw", ["nan", "0", "-0.01", "2"])
def test_daily_loss_rate_does_not_fail_at_startup(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    """日次損失の率は起動時に落とさず、risk_manager で既定へ戻すか無効にする。"""
    monkeypatch.setenv("MAX_DAILY_LOSS_RATE", raw)
    Settings(_env_file=None)


@pytest.mark.parametrize("raw", BAD_RATES)
def test_bad_env_and_settings_rate_falls_back_to_code_default(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    """環境変数と settings の値が同じ悪い値でも、0.02 に戻る。"""
    _env(monkeypatch, MAX_DAILY_LOSS_RATE=raw)
    with patch("src.trading.risk_manager.MAX_DAILY_LOSS_RATE", float(raw)):
        rate = RiskManager._resolve_daily_loss_rate()
    assert rate == 0.02


@pytest.mark.parametrize("raw", BAD_RATES)
def test_bad_settings_rate_without_env_falls_back_to_code_default(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    """.env にだけ悪い値があり os の環境に無いときも、0.02 に戻る。"""
    monkeypatch.delenv("MAX_DAILY_LOSS_RATE", raising=False)
    monkeypatch.setenv("DISABLE_DAILY_LOSS_GUARD", "")
    with patch("src.trading.risk_manager.MAX_DAILY_LOSS_RATE", float(raw)):
        rate = RiskManager._resolve_daily_loss_rate()
    assert rate == 0.02


def test_unparsable_env_with_bad_settings_falls_back_to_code_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _env(monkeypatch, MAX_DAILY_LOSS_RATE="abc")
    with patch("src.trading.risk_manager.MAX_DAILY_LOSS_RATE", math.nan):
        assert RiskManager._resolve_daily_loss_rate() == 0.02


def test_default_rate_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MAX_DAILY_LOSS_RATE", raising=False)
    monkeypatch.setenv("DISABLE_DAILY_LOSS_GUARD", "")
    assert RiskManager._resolve_daily_loss_rate() == 0.02
    _env(monkeypatch, MAX_DAILY_LOSS_RATE="0.01")
    assert RiskManager._resolve_daily_loss_rate() == 0.01


@pytest.mark.parametrize("raw", ["0", "-0.01"])
def test_finite_non_positive_rate_still_disables_guard(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    _env(monkeypatch, MAX_DAILY_LOSS_RATE=raw)
    assert RiskManager._resolve_daily_loss_rate() is None


@pytest.mark.parametrize("rate", [0.0, -0.01])
def test_finite_non_positive_settings_rate_without_env_disables_guard(
    monkeypatch: pytest.MonkeyPatch, rate: float
) -> None:
    """.env にだけ 0 以下があり os の環境に無いときも、ガードを無効にする（#2962）。"""
    monkeypatch.delenv("MAX_DAILY_LOSS_RATE", raising=False)
    monkeypatch.setenv("DISABLE_DAILY_LOSS_GUARD", "")
    with patch("src.trading.risk_manager.MAX_DAILY_LOSS_RATE", rate):
        assert RiskManager._resolve_daily_loss_rate() is None


@pytest.mark.parametrize("rate", [0.0, -0.01])
def test_non_positive_settings_rate_does_not_stop_gate_at_zero_loss(
    monkeypatch: pytest.MonkeyPatch, rate: float
) -> None:
    """settings だけの 0 以下で、損失0円の朝に daily_loss_limit の止めを出さない（#2962）。"""
    monkeypatch.delenv("MAX_DAILY_LOSS_RATE", raising=False)
    monkeypatch.setenv("DISABLE_DAILY_LOSS_GUARD", "")
    broker = MagicMock(spec=BrokerBase)
    broker.broker_name = "paper"
    broker.get_balance.return_value = 1_000_000.0
    broker.get_positions.return_value = []
    risk = RiskManager(broker, market="us")
    risk._get_daily_realized_loss = MagicMock(return_value=0.0)  # type: ignore[method-assign]
    risk._get_consecutive_losses = MagicMock(return_value=0)  # type: ignore[method-assign]
    with patch("src.trading.risk_manager.MAX_DAILY_LOSS_RATE", rate), patch(
        "src.trading.risk_manager.count_short_positions", return_value=0
    ):
        gate = risk.evaluate_trading_gate()
    assert gate.reason_code != "daily_loss_limit"
    assert gate.is_allowed is True
    assert gate.daily_loss_limit is None


def test_position_cap_holds_with_default_rate() -> None:
    """既定の 0.10 で、Kelly が大きくても1銘柄の上限で止まる。"""
    balance = 1_000_000.0
    broker = MagicMock(spec=BrokerBase)
    broker.broker_name = "paper"
    broker.get_balance.return_value = balance
    broker.get_positions.return_value = []
    risk = RiskManager(broker, market="us")
    risk.get_current_dd_ratio = MagicMock(return_value=0.0)
    with patch("src.trading.risk_manager.HALF_KELLY", 1.0), patch(
        "src.trading.risk_manager.compute_vix_position_scale", return_value=1.0
    ):
        qty = risk.calc_position_size("AAPL", 100.0, win_rate=0.9, avg_win=0.05, avg_loss=0.01)
    assert qty == int(balance * 0.10 / 100.0)
