"""regime_exposure_stats を足しても、結果の既存の鍵の値が変わらないことのテスト（#3158）。

指紋は、鍵を足す前のコードで同じ取得の差し替えから作った結果の、既存の9つの鍵の値を
小数9桁に丸めて JSON にした sha256 である。取得は差し替え、外へ取りに行かない。
"""

import hashlib
import json

import numpy as np
import pandas as pd

from src.backtest.index_strategies_report import (
    REQUIRED_REPORT_KEYS,
    IndexStrategyParams,
    build_index_strategies_report,
)

_START = "1999-03-10"
_END = "2026-12-06"
_DAYS = 400
# 片道の費用（#3165）は0にし、足した鍵（params.one_way_cost と組の trades・one_way_cost）は
# 指紋から除く。率0で前と同じ値になることも、この指紋で確かめる
_PARAMS = IndexStrategyParams(
    regime_leverage=1.5, atr_mult=2.5, annual_interest=0.04, one_way_cost=0.0
)
_ADDED_KEYS = {"one_way_cost", "trades"}
# 組の行に足した戻るまでの日数（#3197）は組の行からだけ除く。strategies と
# regime_leverage_sweep の max_recovery_days は前からある値なので指紋に残す
_ADDED_BY_SECTION = {
    "regime_variant_sweep": frozenset(_ADDED_KEYS | {"max_recovery_days"}),
}
_EXISTING_KEYS = (
    "period",
    "rows",
    "synthesis",
    "params",
    "strategies",
    "regime_leverage_sweep",
    "regime_variant_sweep",
    "yearly_returns",
    "max_drawdown_period",
)
_FINGERPRINT = "7d10677eae30c76e65ddf07824d46c76cb7ca38c7efcdb400678a7d5003593c4"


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


def _rounded(value, added=frozenset(_ADDED_KEYS)):
    if isinstance(value, float):
        return round(value, 9)
    if isinstance(value, dict):
        return {key: _rounded(item, added) for key, item in value.items() if key not in added}
    if isinstance(value, list):
        return [_rounded(item, added) for item in value]
    return value


def _fingerprint(report: dict) -> str:
    existing = {
        key: _rounded(report[key], _ADDED_BY_SECTION.get(key, frozenset(_ADDED_KEYS)))
        for key in _EXISTING_KEYS
    }
    text = json.dumps(existing, ensure_ascii=False, sort_keys=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_existing_keys_values_unchanged():
    report = build_index_strategies_report(_fetch, _START, _END, _PARAMS)

    assert _fingerprint(report) == _FINGERPRINT


def test_existing_keys_come_first_in_same_order():
    report = build_index_strategies_report(_fetch, _START, _END, _PARAMS)

    assert tuple(report)[: len(_EXISTING_KEYS)] == _EXISTING_KEYS


def test_required_report_keys_unchanged():
    assert REQUIRED_REPORT_KEYS == (
        "regime_variant_sweep",
        "yearly_returns",
        "max_drawdown_period",
        # 割合の組の表（#3645）が無い前の結果は流し直す
        "allocation_ratio_sweep",
    )
