"""build_index_strategies_report のレジームの曲線の呼び出しのテスト（#3103）。

戦略の表（strategies・yearly_returns・max_drawdown_period）と倍率の表（regime_leverage_sweep）の
レジームと損切りつきの値が、計算の関数を同じ引数で直接呼んだ値と同じであることを確かめる。
取得は差し替え、外へ取りに行かない。
"""

import numpy as np
import pandas as pd
import pytest

from src.backtest.index_strategies import drawdown_stats, simulate_regime_leverage
from src.backtest.index_strategies_report import (
    LEVERAGE_SWEEP,
    IndexStrategyParams,
    _stats_dict,
    build_index_strategies_report,
    max_drawdown_period,
    yearly_returns,
)
from src.backtest.index_strategies_stop import simulate_regime_leverage_with_stop

_START = "1999-03-10"
_END = "2026-12-06"
_DAYS = 400
_PARAMS = IndexStrategyParams(regime_leverage=1.5, atr_mult=2.5, annual_interest=0.04)


def _ohlc(start: str, days: int, seed: int) -> pd.DataFrame:
    index = pd.bdate_range(start, periods=days)
    rng = np.random.default_rng(seed)
    trend = np.linspace(0, 0.5, days) + 0.2 * np.sin(np.linspace(0, 8, days))
    close = 100 * np.exp(trend + rng.normal(0, 0.01, days).cumsum())
    return pd.DataFrame(
        {"Open": close * 0.999, "High": close * 1.01, "Low": close * 0.99, "Close": close},
        index=index,
    )


def _fetch(ticker: str, start: str, end: str) -> pd.DataFrame:
    if ticker == "^IRX":
        frame = _ohlc("2000-01-03", _DAYS, 5)
        frame["Close"] = 4.0
        return frame
    starts = {"TQQQ": "2000-06-01", "SHY": "2000-03-01"}
    return _ohlc(starts.get(ticker, "2000-01-03"), _DAYS, sum(map(ord, ticker)))


def _regime_ohlc() -> pd.DataFrame:
    return _fetch(_PARAMS.regime_symbol, _START, _END).sort_index()


def _plain(leverage: float) -> pd.Series:
    return simulate_regime_leverage(
        _regime_ohlc()["Close"],
        leverage,
        _PARAMS.annual_interest,
        one_way_cost=_PARAMS.one_way_cost,
    )


def _stopped(leverage: float) -> pd.Series:
    return simulate_regime_leverage_with_stop(
        _regime_ohlc(),
        leverage,
        _PARAMS.atr_mult,
        _PARAMS.annual_interest,
        one_way_cost=_PARAMS.one_way_cost,
    )


def test_params_one_way_cost_is_not_zero():
    # regime と regime_atr_stop が同じ片道の費用で作られることを、0でない率で確かめる（#3187）
    assert _PARAMS.one_way_cost > 0


@pytest.fixture(scope="module", name="report")
def _report() -> dict:
    return build_index_strategies_report(_fetch, _START, _END, _PARAMS)


def test_strategy_table_uses_regime_leverage_curves(report):
    plain = _plain(_PARAMS.regime_leverage)
    stopped = _stopped(_PARAMS.regime_leverage)

    assert report["strategies"]["regime"] == _stats_dict(drawdown_stats(plain))
    assert report["strategies"]["regime_atr_stop"] == _stats_dict(drawdown_stats(stopped))
    assert report["yearly_returns"]["regime"] == yearly_returns(plain)
    assert report["yearly_returns"]["regime_atr_stop"] == yearly_returns(stopped)
    assert report["max_drawdown_period"]["regime"] == max_drawdown_period(plain)
    assert report["max_drawdown_period"]["regime_atr_stop"] == max_drawdown_period(stopped)


def test_leverage_sweep_uses_same_curves(report):
    expected = []
    for leverage in LEVERAGE_SWEEP:
        plain = drawdown_stats(_plain(leverage))
        stopped = drawdown_stats(_stopped(leverage))
        expected.append(
            {
                "leverage": leverage,
                "max_drawdown": plain.max_drawdown,
                "atr_stop_max_drawdown": stopped.max_drawdown,
                "regime": _stats_dict(plain),
                "regime_atr_stop": _stats_dict(stopped),
            }
        )

    assert report["regime_leverage_sweep"] == expected


def test_sweep_row_at_regime_leverage_matches_strategy_table(report):
    row = next(
        r for r in report["regime_leverage_sweep"] if r["leverage"] == _PARAMS.regime_leverage
    )

    assert row["regime"] == report["strategies"]["regime"]
    assert row["regime_atr_stop"] == report["strategies"]["regime_atr_stop"]


def test_report_keys_and_order_unchanged(report):
    assert list(report) == [
        "period",
        "rows",
        "synthesis",
        "params",
        "strategies",
        "regime_leverage_sweep",
        "regime_variant_sweep",
        "yearly_returns",
        "max_drawdown_period",
        "regime_exposure_stats",
        "regime_tail_returns",
        "regime_atr_stop_exits",
        "allocation_ratio_sweep",
        # コードの版（#3930）
        "code_version",
    ]
    assert list(report["strategies"]) == [
        "allocation",
        "regime",
        "regime_atr_stop",
        "buy_and_hold_qqq",
        "buy_and_hold_spy",
    ]
