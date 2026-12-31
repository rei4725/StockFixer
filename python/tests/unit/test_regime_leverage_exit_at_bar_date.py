"""レジームレバレッジの日次の回が、最後でない足で決済に当たったとき、決済の行を足の日に
そろえること(#3017)

前の回は JST 7/14 07:30(7/13 の足まで判定)。7/15 の回が落ち、JST 7/16 07:30 の回が 7/14 と
7/15 の2本を古い順に判定する。1本目の 7/14 は寄りから損切りの線を割り、始値で約定する。
決済の行の時刻は 7/14 の足の引け、金利の日数は 7/14 の足の日まで、円の値段は 7/14 の
ドル円で書く。最後の足で決済する道は今までどおり判定した回の今とレートで書く。
"""

from datetime import datetime
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from tests.unit.split_step_bars import no_split_step_bars

from config.settings import REGIME_LEVERAGE_SLIPPAGE_PCT
from src.trading.regime_leverage_strategy.bar_calendar import _bar_close_at
from src.trading.regime_leverage_strategy.service import (
    compute_equity_now,
    run_regime_leverage_daily_margin_check,
)
from src.trading.regime_leverage_strategy.types import RegimeLeverageSnapshot

_SERVICE = "src.trading.regime_leverage_strategy.service"
_BAR_FX = "src.trading.regime_leverage_strategy.bar_fx"
_JST = ZoneInfo("Asia/Tokyo")
_RUN = datetime(2026, 7, 16, 7, 30, tzinfo=_JST)
_FIRST_BAR = "2026-07-14"
_SECOND_BAR = "2026-07-15"
_FIRST_BAR_RATE = 140.0
_LATEST_RATE = 146.0
_GAP_USD = 440.0


def _clock(moment: datetime) -> type[datetime]:
    class _Frozen(datetime):
        @classmethod
        def now(cls, tz=None):  # type: ignore[no-untyped-def, override]
            if tz is None:
                return moment.replace(tzinfo=None)
            return moment.astimezone(tz)

    return _Frozen


def _holding() -> RegimeLeverageSnapshot:
    return RegimeLeverageSnapshot(
        id=1,
        executed_at=datetime(2026, 7, 13, 22, 30),
        action="noop",
        reason="daily_noop",
        spy_price_usd=500.0,
        usdjpy_rate=145.0,
        shares=27.0,
        entry_date=datetime(2026, 1, 2),
        entry_price_jpy=72500.0,
        entry_commission_jpy=0.0,
        equity_at_entry_jpy=1_000_000.0,
        stop_price_jpy=65000.0,
        equity_now_jpy=1_000_000.0,
        maintenance_ratio=None,
    )


def _port(gap_day: str, fx: dict[str, float]) -> MagicMock:
    """7/15 までの日足で、gap_day の寄りと安値が 440 ドルの口。ドル円は fx の日と値"""
    idx = pd.bdate_range(end=_SECOND_BAR, periods=260)
    prices = pd.Series(500.0, index=idx)
    df = pd.DataFrame(
        {
            "Open": prices,
            "High": prices + 2,
            "Low": prices - 2,
            "Close": prices,
            "Volume": 1_000_000,
        },
        index=idx,
    )
    df.loc[pd.Timestamp(gap_day), ["Open", "Low"]] = _GAP_USD
    port = MagicMock()
    port.get_splits.return_value = pd.Series(dtype=float)  # 分割の無い銘柄(#3367)
    port.get_ohlcv.return_value = no_split_step_bars()
    port.get_stock_data.return_value = df
    port.get_forex_data.return_value = pd.DataFrame(
        {"Close": list(fx.values())}, index=pd.to_datetime(list(fx.keys()))
    )
    return port


def _run(port: MagicMock) -> tuple:
    with (
        patch(f"{_SERVICE}.datetime", _clock(_RUN)),
        patch(f"{_SERVICE}.get_latest_snapshot", return_value=_holding()),
        patch(f"{_SERVICE}.get_last_daily_check_at", return_value=None),
        patch(f"{_SERVICE}.insert_snapshot") as mock_insert,
    ):
        decision = run_regime_leverage_daily_margin_check(port)
    mock_insert.assert_called_once_with(decision)
    return decision


def _expected_equity(rate: float, at: datetime) -> float:
    exit_price_jpy = _GAP_USD * rate * (1 - REGIME_LEVERAGE_SLIPPAGE_PCT)
    # 決済の手数料: 439.56 ドル×27株×0.33% は上限の 16.5 ドル。決済に使ったレートで円にする(#3940)
    return compute_equity_now(_holding(), exit_price_jpy, at) - 16.5 * rate


def test_exit_on_first_of_two_bars_is_written_at_bar_close_with_bar_rate():
    """1本目で損切りに当たると、時刻・金利の日数・ドル円を1本目の足の日で書くこと"""
    port = _port(_FIRST_BAR, {_FIRST_BAR: _FIRST_BAR_RATE, _SECOND_BAR: _LATEST_RATE})

    decision = _run(port)

    bar_close = _bar_close_at(_FIRST_BAR)
    assert decision.reason == "initial_stop"
    assert decision.executed_at == bar_close
    assert decision.usdjpy_rate == _FIRST_BAR_RATE
    assert decision.equity_now_jpy == pytest.approx(_expected_equity(_FIRST_BAR_RATE, bar_close))
    # 判定した回の今とレートで書いた値とは違う(金利が1日分、為替が6円分)
    assert decision.equity_now_jpy != pytest.approx(_expected_equity(_LATEST_RATE, _RUN))


def test_exit_on_first_bar_uses_latest_rate_with_warning_when_bar_rate_is_missing():
    """足の日以前のドル円が無ければ、今のレートで書き WARNING を出すこと(時刻と日数は足の日)"""
    port = _port(_FIRST_BAR, {_SECOND_BAR: _LATEST_RATE})

    with patch(f"{_BAR_FX}.logger") as mock_logger:
        decision = _run(port)

    bar_close = _bar_close_at(_FIRST_BAR)
    assert decision.executed_at == bar_close
    assert decision.usdjpy_rate == _LATEST_RATE
    assert decision.equity_now_jpy == pytest.approx(_expected_equity(_LATEST_RATE, bar_close))
    mock_logger.warning.assert_called_once()


def test_exit_on_bar_uses_last_rate_on_or_before_bar_date():
    """足の日にドル円の行が無ければ、足の日より前の最後の行を使うこと"""
    port = _port(_FIRST_BAR, {"2026-07-13": _FIRST_BAR_RATE, _SECOND_BAR: _LATEST_RATE})

    decision = _run(port)

    assert decision.usdjpy_rate == _FIRST_BAR_RATE


def test_exit_on_last_bar_keeps_run_time_and_latest_rate():
    """最後の足で決済する道は、今までどおり判定した回の今と最新のレートで書くこと"""
    port = _port(_SECOND_BAR, {_FIRST_BAR: _FIRST_BAR_RATE, _SECOND_BAR: _LATEST_RATE})

    decision = _run(port)

    assert decision.reason == "initial_stop"
    assert decision.executed_at is None
    assert decision.usdjpy_rate == _LATEST_RATE
    assert decision.equity_now_jpy == pytest.approx(_expected_equity(_LATEST_RATE, _RUN))
