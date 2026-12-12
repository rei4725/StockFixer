"""index_strategies_summary の鍵の写しが、書く側の backtest の鍵とそろっているか（#3146）。

reporting は backtest を import しないので、欄の名前を手で写している。書く側に戦略や欄を
足したとき、表が黙って列を落とさないよう、ここで突き合わせる。取得は差し替える。
"""

from dataclasses import fields

import numpy as np
import pandas as pd

from src.backtest import index_strategies_report as writer
from src.backtest.index_strategies import DrawdownStats
from src.reporting import index_strategies_summary as reader


def _ohlc(start: str, days: int, seed: int) -> pd.DataFrame:
    index = pd.bdate_range(start, periods=days)
    rng = np.random.default_rng(seed)
    trend = np.linspace(0, 1.0, days) + 0.3 * np.sin(np.linspace(0, 12, days))
    close = 100 * np.exp(trend + rng.normal(0, 0.01, days).cumsum())
    return pd.DataFrame(
        {"Open": close * 0.999, "High": close * 1.01, "Low": close * 0.99, "Close": close},
        index=index,
    )


def _fake_fetch(ticker: str, start: str, end: str) -> pd.DataFrame:
    if ticker == "^IRX":
        frame = _ohlc("2000-01-03", 900, 5)
        frame["Close"] = 4.0
        return frame
    starts = {"QQQ": "2000-01-03", "SPY": "2000-01-03", "TQQQ": "2001-06-01", "SHY": "2001-01-01"}
    return _ohlc(starts[ticker], 900, sum(map(ord, ticker)))


def test_strategy_keys_match_writer_in_order():
    assert reader.STRATEGY_KEYS == writer.STRATEGY_KEYS


def test_stat_keys_match_drawdown_stats_fields():
    assert set(reader.STAT_KEYS) == {field.name for field in fields(DrawdownStats)}
    assert set(reader.LEVERAGE_STAT_KEYS) <= {field.name for field in fields(DrawdownStats)}


def test_period_keys_match_max_drawdown_period():
    index = pd.bdate_range("2024-01-01", periods=5)
    equity = pd.Series([1.0, 1.2, 0.9, 1.1, 1.3], index=index)

    assert set(reader.PERIOD_KEYS) == set(writer.max_drawdown_period(equity))


def test_leverage_variants_are_keys_of_sweep_rows():
    report = writer.build_index_strategies_report(_fake_fetch, "1999-03-10", "2026-12-06")

    assert report["regime_leverage_sweep"]
    for row in report["regime_leverage_sweep"]:
        for variant in reader.LEVERAGE_VARIANTS:
            assert variant in row
            assert set(reader.LEVERAGE_STAT_KEYS) <= set(row[variant])
