"""regime_stop_exit_counts の入った回・損切りで出た回・流れの転換で出た回・同じ日の入り直しの数と、
結果の鍵・表のテスト（#3238）。

日付は 2024-01-01（月曜）からの営業日で、index[4]・[9]・[14]・[19]・[24]・[29]・[34]・[39] が
金曜（週の最後の営業日）になる。期待の値は index_strategies_stop.py の決め方を手で追って書く。
"""

import math

import numpy as np
import pandas as pd
import pytest

from src.backtest.index_strategies_report import (
    IndexStrategyParams,
    build_index_strategies_report,
)
from src.backtest.index_strategies_stop import (
    regime_stop_exit_counts,
    simulate_regime_leverage_with_stop,
)
from src.reporting import index_strategies_summary as reader

_START = "1999-03-10"
_END = "2026-12-06"
_PARAMS = IndexStrategyParams(atr_mult=2.5)


def _three_exits_frame() -> pd.DataFrame:
    """100 が19日、金曜 index[19] に110で入り、3つの出方を1つずつ含む形（ma_window=2・atr_mult=1）。

    - 金曜 index[24]: 安値100で線を割って出て、終値115で同じ日に入り直す
    - 火曜 index[26]: 安値111で新しい線（約111.56）を割って出る
    - 金曜 index[29]: 終値117が2日の線より上で入る
    - 金曜 index[34]: 終値119が2日の線（120）より下で、流れの転換で出る（次の日から現金）
    - 金曜 index[39]: 終値119は2日の線（119）より上でないので入らない
    """
    close = (
        [100.0] * 19
        + [110.0, 111.0, 112.0, 113.0, 114.0, 115.0, 116.0, 116.0, 116.0, 116.0, 117.0]
        + [118.0, 119.0, 120.0, 121.0, 119.0]
        + [119.0] * 5
    )
    values = np.array(close, dtype=float)
    index = pd.bdate_range("2024-01-01", periods=len(values))
    ohlc = pd.DataFrame(
        {"Open": values, "High": values + 1, "Low": values - 1, "Close": values}, index=index
    )
    ohlc.loc[ohlc.index[24], ["Open", "High", "Low"]] = [112.0, 116.0, 100.0]
    ohlc.loc[ohlc.index[25], "Low"] = 115.0
    ohlc.loc[ohlc.index[26], ["Open", "Low"]] = [116.0, 111.0]
    return ohlc


def _curve_stop_days(ohlc: pd.DataFrame, equity: pd.Series) -> list[pd.Timestamp]:
    """倍率1・金利0・費用0の曲線で、その日の騰落が終値でも0でもない日（線の値段か始値で決まる日）。"""
    ratio = (equity / equity.shift(1)).to_numpy()
    close_ratio = (ohlc["Close"] / ohlc["Close"].shift(1)).to_numpy()
    return [
        ohlc.index[i]
        for i in range(1, len(ohlc))
        if not math.isclose(ratio[i], close_ratio[i]) and not math.isclose(ratio[i], 1.0)
    ]


def test_counts_three_kinds_of_exits():
    ohlc = _three_exits_frame()

    counts = regime_stop_exit_counts(ohlc, atr_mult=1.0, ma_window=2)

    assert counts.entries == 3  # index[19]・[24]・[29]
    assert counts.stop_exits == 2  # index[24]（週末）・[26]（火曜）
    assert counts.regime_exits == 1  # index[34]
    assert counts.same_day_reentries == 1  # index[24]
    assert counts.stop_exit_dates == (ohlc.index[24], ohlc.index[26])
    # 持った日は index[20]〜[24]・[25]〜[26]・[30]〜[34] の12日
    assert math.isclose(counts.exposure, 12 / 40)


def test_stop_dates_match_curve_stop_days():
    ohlc = _three_exits_frame()

    counts = regime_stop_exit_counts(ohlc, atr_mult=1.0, ma_window=2)
    equity = simulate_regime_leverage_with_stop(ohlc, 1.0, atr_mult=1.0, ma_window=2)

    assert list(counts.stop_exit_dates) == _curve_stop_days(ohlc, equity)


def test_stop_dates_match_curve_on_random_walk():
    days = 600
    rng = np.random.default_rng(7)
    close = 100 * np.exp(rng.normal(0.0005, 0.015, days).cumsum())
    index = pd.bdate_range("2010-01-04", periods=days)
    ohlc = pd.DataFrame(
        {
            "Open": close * (1 + rng.normal(0, 0.004, days)),
            "High": close * 1.012,
            "Low": close * (1 - np.abs(rng.normal(0.012, 0.01, days))),
            "Close": close,
        },
        index=index,
    )

    counts = regime_stop_exit_counts(ohlc, atr_mult=1.5, ma_window=50)
    equity = simulate_regime_leverage_with_stop(ohlc, 1.0, atr_mult=1.5, ma_window=50)

    assert counts.stop_exits > 0
    assert list(counts.stop_exit_dates) == _curve_stop_days(ohlc, equity)


def test_no_entry_without_uptrend():
    ohlc = _three_exits_frame().iloc[:19]

    counts = regime_stop_exit_counts(ohlc, atr_mult=1.0, ma_window=2)

    assert (counts.entries, counts.stop_exits, counts.regime_exits) == (0, 0, 0)
    assert counts.same_day_reentries == 0
    assert counts.exposure == 0.0
    assert counts.stop_exit_dates == ()


def _ohlc(start: str, days: int, seed: int) -> pd.DataFrame:
    index = pd.bdate_range(start, periods=days)
    rng = np.random.default_rng(seed)
    trend = np.linspace(0, 0.5, days) + 0.2 * np.sin(np.linspace(0, 8, days))
    close = 100 * np.exp(trend + rng.normal(0, 0.01, days).cumsum())
    return pd.DataFrame(
        {"Open": close * 0.999, "High": close * 1.01, "Low": close * 0.97, "Close": close},
        index=index,
    )


def _fetch(ticker: str, start: str, end: str) -> pd.DataFrame:
    if ticker == "^IRX":
        frame = _ohlc("2000-01-03", 400, 5)
        frame["Close"] = 4.0
        return frame
    starts = {"TQQQ": "2000-06-01", "SHY": "2000-03-01"}
    return _ohlc(starts.get(ticker, "2000-01-03"), 400, sum(map(ord, ticker)))


@pytest.fixture(scope="module", name="report")
def _report() -> dict:
    return build_index_strategies_report(_fetch, _START, _END, _PARAMS)


def test_report_writes_counts_at_params_atr_mult(report):
    ohlc = _fetch(_PARAMS.regime_symbol, _START, _END).sort_index()
    counts = regime_stop_exit_counts(ohlc, _PARAMS.atr_mult)

    # 後から足した鍵（#3645 の allocation_ratio_sweep）はこの後ろに並ぶ
    keys = list(report)
    assert keys[keys.index("regime_tail_returns") + 1] == "regime_atr_stop_exits"
    assert report["regime_atr_stop_exits"] == {
        "atr_mult": _PARAMS.atr_mult,
        "entries": counts.entries,
        "stop_exits": counts.stop_exits,
        "regime_exits": counts.regime_exits,
        "same_day_reentries": counts.same_day_reentries,
        "exposure": counts.exposure,
    }


def test_stop_exits_columns_match_writer_keys(report):
    assert list(reader.STOP_EXITS_COLUMNS) == list(report["regime_atr_stop_exits"])

    table = reader.build_stop_exits_table(report)
    assert list(table.columns) == list(reader.STOP_EXITS_COLUMNS)
    assert len(table) == 1
    assert table.iloc[0]["stop_exits"] == report["regime_atr_stop_exits"]["stop_exits"]


def test_stop_exits_table_is_empty_with_columns_for_old_report():
    table = reader.build_stop_exits_table({"strategies": {}})

    assert table.empty
    assert list(table.columns) == list(reader.STOP_EXITS_COLUMNS)


def test_stop_exits_table_is_last_builder():
    assert list(reader.TABLE_BUILDERS)[-2:] == ["tail", "stop_exits"]
    assert reader.build_index_strategies_table({}, "stop_exits").empty
