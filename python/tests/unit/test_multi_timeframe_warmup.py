"""週足・月足の特徴量を窓より前の足で暖める（#2363）。"""

import numpy as np
import pandas as pd

from src.market_data.technical import add_technical_indicators

_MTF_COLS = [
    f"{prefix}_{name}"
    for prefix in ("weekly", "monthly")
    for name in ("close_vs_ema_fast", "close_vs_ema_slow", "ema_gap", "rsi", "macd_diff")
]
_DAILY_COLS = ["macd", "macd_signal", "macd_diff", "ema_fast", "ema_slow", "rsi", "atr", "obv"]


def _synthetic_bars(years: int = 8) -> pd.DataFrame:
    idx = pd.bdate_range("2018-01-01", periods=years * 261)
    rng = np.random.default_rng(2363)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, len(idx))))
    return pd.DataFrame(
        {
            "Open": close * 0.995,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": rng.integers(1_000, 10_000, len(idx)).astype(float),
        },
        index=idx,
    )


def _split(bars: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    start = bars.index[-1] - pd.Timedelta(days=5 * 365)
    return bars[bars.index < start], bars[bars.index >= start]


def test_warmed_multi_timeframe_matches_full_history():
    bars = _synthetic_bars()
    before, window = _split(bars)
    full = add_technical_indicators(bars).loc[window.index]

    warmed = add_technical_indicators(window, warmup=before)

    pd.testing.assert_frame_equal(warmed[_MTF_COLS], full[_MTF_COLS])


def test_unwarmed_window_differs_from_full_history():
    """暖めの足が無いと、窓の古い行の月足の列は全期間で作った値とずれる（直す前の形）。"""
    bars = _synthetic_bars()
    _, window = _split(bars)
    full = add_technical_indicators(bars).loc[window.index]

    cold = add_technical_indicators(window)

    first_year = window.index[:261]
    gap = (
        cold.loc[first_year, "monthly_close_vs_ema_slow"]
        - full.loc[first_year, "monthly_close_vs_ema_slow"]
    ).abs()
    assert gap.max() > 0.01


def test_warmup_keeps_daily_indicators_and_columns():
    bars = _synthetic_bars()
    before, window = _split(bars)

    cold = add_technical_indicators(window)
    warmed = add_technical_indicators(window, warmup=before)

    assert list(warmed.columns) == list(cold.columns)
    assert warmed.index.equals(window.index)
    pd.testing.assert_frame_equal(warmed[_DAILY_COLS], cold[_DAILY_COLS])


def test_empty_or_overlapping_warmup_is_ignored():
    bars = _synthetic_bars(years=3)
    _, window = _split(bars)
    cold = add_technical_indicators(window)

    # 窓と重なる足（テストの差し替えで同じ足が返るときなど）は暖めに使わない
    same = add_technical_indicators(window, warmup=window)
    empty = add_technical_indicators(window, warmup=window.iloc[0:0])

    pd.testing.assert_frame_equal(same, cold)
    pd.testing.assert_frame_equal(empty, cold)
