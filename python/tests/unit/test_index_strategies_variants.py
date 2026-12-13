"""指数の流れの戦略の日の判定・荒さに合わせた倍率・1.0 より小さいレバレッジ（#2748）。"""

import numpy as np
import pandas as pd
import pytest
from tests.unit.test_index_strategies_stage import _fake_fetch

from src.backtest.index_strategies import (
    drawdown_stats,
    regime_exposure,
    simulate_regime_leverage,
    vol_target_multiplier,
)
from src.backtest.index_strategies_report import (
    LEVERAGE_SWEEP,
    VARIANT_FIXED_LEVERAGES,
    VARIANT_TARGET_VOLS,
    IndexStrategyParams,
    build_index_strategies_report,
)


def _wed_break_close() -> pd.Series:
    # 2024-01-01 は月曜。3日線（ma_window=3）で、水曜（3日）に線を割り、金曜まで下のまま
    index = pd.bdate_range("2024-01-01", periods=10)
    values = [100, 101, 102, 103, 104, 105, 106, 90, 89, 88]
    return pd.Series(values, index=index, dtype=float)


def test_daily_regime_goes_to_cash_the_day_after_the_close_breaks_the_line():
    close = _wed_break_close()
    exp = regime_exposure(close, ma_window=3, daily=True)

    break_day = close.index[7]
    assert exp[break_day] == 1.0  # 割った日の騰落には乗る（先読みしない）
    assert exp[close.index[8]] == 0.0  # 次の日から現金
    assert exp[close.index[9]] == 0.0


def test_weekly_regime_is_unchanged_by_default():
    close = _wed_break_close()
    exp = regime_exposure(close, ma_window=3)
    # 週の判定は金曜の終値で決めるので、水曜に割っても次の週の月曜まで持つ
    assert exp[close.index[8]] == 1.0


def test_vol_target_multiplier_is_capped_at_two():
    index = pd.bdate_range("2024-01-01", periods=40)
    rng = np.random.default_rng(0)
    calm = pd.Series(100 * np.exp(rng.normal(0, 0.0005, 40).cumsum()), index=index)
    mult = vol_target_multiplier(calm, target_vol=0.20, window=20)

    assert mult.iloc[:20].eq(0.0).all()  # 荒さが出るまでは持たない
    assert mult.iloc[20:].max() == pytest.approx(2.0)
    assert mult.max() <= 2.0


def test_vol_target_multiplier_scales_down_when_rough():
    index = pd.bdate_range("2024-01-01", periods=40)
    rough = pd.Series(100.0, index=index)
    rough[1::2] = 110.0
    mult = vol_target_multiplier(rough, target_vol=0.16, window=20)
    assert 0 < mult.iloc[-1] < 0.2


def test_simulate_with_vol_target_uses_previous_close_multiplier():
    index = pd.bdate_range("2024-01-01", periods=30)
    close = pd.Series(np.linspace(100, 130, 30), index=index)
    eq = simulate_regime_leverage(close, 1.0, ma_window=3, daily=True, target_vol=0.20)
    returns = close.pct_change().fillna(0.0)
    mult = vol_target_multiplier(close, 0.20).shift(1).fillna(0.0)
    exp = regime_exposure(close, 3, daily=True)
    expected = (1 + exp * mult * returns).cumprod()
    pd.testing.assert_series_equal(eq, expected, check_names=False)


def test_leverage_below_one_charges_no_interest():
    close = pd.Series(np.linspace(100, 110, 10), index=pd.bdate_range("2024-01-01", periods=10))
    half = simulate_regime_leverage(close, 0.5, annual_interest=0.252, ma_window=3)
    exp = regime_exposure(close, 3)
    expected = (1 + exp * close.pct_change().fillna(0.0) * 0.5).cumprod()
    pd.testing.assert_series_equal(half, expected, check_names=False)


def test_report_has_variant_sweep_rows_and_keeps_old_sweep():
    report = build_index_strategies_report(_fake_fetch, "1999-03-10", "2026-12-06")

    assert [row["leverage"] for row in report["regime_leverage_sweep"]] == list(LEVERAGE_SWEEP)
    rows = report["regime_variant_sweep"]
    expected = len(VARIANT_FIXED_LEVERAGES) * 2 + len(VARIANT_TARGET_VOLS) * 2
    assert len(rows) == expected
    for row in rows:
        assert set(row) == {
            "leverage",
            "speed",
            "sizing",
            "target_vol",
            "max_drawdown",
            "cagr",
            "calmar",
            "max_recovery_days",
            "trades",
            "one_way_cost",
        }
        assert row["speed"] in {"weekly", "daily"}
        assert row["sizing"] in {"fixed", "vol_target"}
        assert 0 <= row["max_drawdown"] <= 1
    fixed = {(r["leverage"], r["speed"]) for r in rows if r["sizing"] == "fixed"}
    assert (0.5, "daily") in fixed and (1.0, "weekly") in fixed
    vt = [r for r in rows if r["sizing"] == "vol_target"]
    assert {r["target_vol"] for r in vt} == set(VARIANT_TARGET_VOLS)
    assert all(r["leverage"] == 2.0 for r in vt)


def test_variant_rows_carry_max_recovery_days_of_the_same_curve():
    # 組の行の戻るまでの日数は、同じ組の曲線の drawdown_stats の値と等しい（#3197）
    params = IndexStrategyParams()
    report = build_index_strategies_report(_fake_fetch, "1999-03-10", "2026-12-06", params)
    frames = {
        ticker: _fake_fetch(ticker, "1999-03-10", "2026-12-06").sort_index()
        for ticker in ("QQQ", "SPY")
    }
    index = frames["QQQ"].index.intersection(frames["SPY"].index)
    close = frames["SPY"]["Close"].reindex(index)

    for row in report["regime_variant_sweep"]:
        curve = simulate_regime_leverage(
            close,
            row["leverage"],
            params.annual_interest,
            daily=row["speed"] == "daily",
            target_vol=row["target_vol"],
            one_way_cost=params.one_way_cost,
        )
        assert row["max_recovery_days"] == drawdown_stats(curve).max_recovery_days
        assert list(row).index("max_recovery_days") == list(row).index("calmar") + 1
