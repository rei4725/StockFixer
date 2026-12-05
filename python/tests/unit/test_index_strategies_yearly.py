"""指数の流れの戦略の結果の、年ごとの騰落と最大の落ち込みの山・谷・戻った日（#2629）。"""

import pandas as pd
import pytest
from tests.unit.test_index_strategies_stage import _fake_fetch

from src.backtest.index_strategies_report import (
    STRATEGY_KEYS,
    build_index_strategies_report,
    max_drawdown_period,
    yearly_returns,
)


def _curve(points: dict[str, float]) -> pd.Series:
    return pd.Series(list(points.values()), index=pd.DatetimeIndex(list(points)))


def test_yearly_returns_uses_year_end_values_and_edges():
    equity = _curve(
        {
            "2000-06-01": 1.0,
            "2000-12-29": 1.2,
            "2001-03-01": 0.9,
            "2001-12-31": 0.96,
            "2002-01-02": 1.0,
            "2002-02-01": 1.2,
        }
    )

    result = yearly_returns(equity)

    assert list(result) == ["2000", "2001", "2002"]
    assert result["2000"] == pytest.approx(0.2)
    assert result["2001"] == pytest.approx(0.96 / 1.2 - 1)
    assert result["2002"] == pytest.approx(1.2 / 0.96 - 1)


def test_max_drawdown_period_peak_trough_and_recovery():
    equity = _curve(
        {
            "2000-01-03": 1.0,
            "2000-01-04": 1.5,
            "2000-01-05": 1.2,
            "2000-01-06": 1.5,
            "2000-01-07": 0.9,
            "2000-01-10": 1.4,
            "2000-01-11": 1.6,
        }
    )

    result = max_drawdown_period(equity)

    assert result == {"peak": "2000-01-06", "trough": "2000-01-07", "recovered": "2000-01-11"}


def test_max_drawdown_period_unrecovered_is_none():
    equity = _curve({"2000-01-03": 1.0, "2000-01-04": 2.0, "2000-01-05": 1.0, "2000-01-06": 1.5})

    result = max_drawdown_period(equity)

    assert result == {"peak": "2000-01-04", "trough": "2000-01-05", "recovered": None}


def test_max_drawdown_period_without_drawdown_is_all_none():
    equity = _curve({"2000-01-03": 1.0, "2000-01-04": 1.1})

    assert max_drawdown_period(equity) == {"peak": None, "trough": None, "recovered": None}


def test_report_has_yearly_returns_and_drawdown_period():
    report = build_index_strategies_report(_fake_fetch, "1999-03-10", "2026-12-06")

    assert set(report["yearly_returns"]) == set(STRATEGY_KEYS)
    assert set(report["max_drawdown_period"]) == set(STRATEGY_KEYS)
    qqq_years = report["yearly_returns"]["buy_and_hold_qqq"]
    assert list(qqq_years)[0] == "2000"
    growth = 1.0
    for value in qqq_years.values():
        growth *= 1 + value
    qqq = _fake_fetch("QQQ", "", "")["Close"]
    assert growth == pytest.approx(qqq.iloc[-1] / qqq.iloc[0])
    for period in report["max_drawdown_period"].values():
        assert set(period) == {"peak", "trough", "recovered"}
        assert period["peak"] <= period["trough"]
