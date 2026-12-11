"""index_strategies_report の枝のテスト（#3037）。取得は差し替え、外へ取りに行かない。

レジームの銘柄の追加・取得の欠けの ValueError・TQQQ と SHY の欠け・Calmar の無限大・
読めない日付の名前を確かめる。
"""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.backtest.index_strategies import drawdown_stats
from src.backtest.index_strategies_report import (
    IndexStrategyParams,
    _stats_dict,
    build_index_strategies_report,
    latest_report_date,
)

_MODULE = "src.backtest.index_strategies_report"
_START = "1999-03-10"
_END = "2026-12-06"
_DAYS = 400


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


def _replace(overrides: dict, calls: list | None = None):
    def fetch(ticker: str, start: str, end: str):
        if calls is not None:
            calls.append(ticker)
        if ticker in overrides:
            return overrides[ticker]
        return _fetch(ticker, start, end)

    return fetch


def test_regime_symbol_outside_tickers_is_fetched():
    calls: list[str] = []
    report = build_index_strategies_report(
        _replace({}, calls), _START, _END, IndexStrategyParams(regime_symbol="IWM")
    )

    assert "IWM" in calls
    assert report["params"]["regime_symbol"] == "IWM"
    assert report["rows"]["IWM"] == _DAYS
    assert report["synthesis"]["regime"].startswith("IWM ")


def test_regime_symbol_in_tickers_is_not_added():
    calls: list[str] = []
    report = build_index_strategies_report(_replace({}, calls), _START, _END)

    assert calls == ["QQQ", "SPY", "TQQQ", "SHY", "^IRX"]
    assert set(report["rows"]) == {"QQQ", "SPY", "TQQQ", "SHY", "^IRX"}


def test_empty_regime_symbol_raises():
    fetch = _replace({"IWM": pd.DataFrame()})

    with pytest.raises(ValueError, match="IWM の値動きが取れない"):
        build_index_strategies_report(fetch, _START, _END, IndexStrategyParams(regime_symbol="IWM"))


def test_empty_spy_raises():
    with pytest.raises(ValueError, match="SPY の値動きが取れない"):
        build_index_strategies_report(_replace({"SPY": pd.DataFrame()}), _START, _END)


def test_one_overlapping_day_raises():
    qqq = _ohlc("2000-01-03", 5, 1)
    spy = _ohlc("2000-01-07", 5, 2)  # QQQ の最後の日（2000-01-07）だけが重なる
    fetch = _replace({"QQQ": qqq, "SPY": spy})

    with pytest.raises(ValueError, match=r"重なる日が足りない（1 日）"):
        build_index_strategies_report(fetch, _START, _END)


@pytest.mark.parametrize(
    "missing",
    [
        pd.DataFrame(),
        None,
        pd.DataFrame({"Open": [1.0, 2.0]}, index=pd.bdate_range("2000-01-03", periods=2)),
    ],
    ids=["empty", "none", "no_close"],
)
def test_missing_tqqq_and_shy_still_report(missing):
    report = build_index_strategies_report(
        _replace({"TQQQ": missing, "SHY": missing}), _START, _END
    )

    assert "TQQQ の初日（None）" in report["synthesis"]["leveraged"]
    assert "SHY の初日（None）" in report["synthesis"]["bond"]
    assert report["rows"]["TQQQ"] == 0
    assert report["rows"]["SHY"] == 0
    assert report["period"]["trading_days"] == _DAYS
    assert "allocation" in report["strategies"]


def test_stats_dict_turns_infinite_calmar_into_none():
    rising = pd.Series([100.0, 101.0, 102.0, 103.0], index=pd.bdate_range("2020-01-01", periods=4))
    stats = drawdown_stats(rising)

    assert stats.max_drawdown == 0
    assert stats.calmar == float("inf")
    assert _stats_dict(stats)["calmar"] is None


def test_stats_dict_keeps_finite_calmar():
    curve = pd.Series([100.0, 90.0, 110.0], index=pd.bdate_range("2020-01-01", periods=3))
    stats = drawdown_stats(curve)

    assert _stats_dict(stats)["calmar"] == pytest.approx(stats.calmar)


def test_latest_report_date_skips_unreadable_name(tmp_path):
    (tmp_path / "2026-02-30.json").write_text("{}", encoding="utf-8")
    (tmp_path / "2026-01-15.json").write_text("{}", encoding="utf-8")
    (tmp_path / "2025-12-31.json").write_text("{}", encoding="utf-8")

    with patch(f"{_MODULE}.logger") as mock_logger:
        latest = latest_report_date(str(tmp_path))

    assert latest is not None and latest.isoformat() == "2026-01-15"
    mock_logger.warning.assert_called_once()
    assert "2026-02-30.json" in mock_logger.warning.call_args.args


def test_latest_report_date_only_unreadable_returns_none(tmp_path):
    (tmp_path / "2026-02-30.json").write_text("{}", encoding="utf-8")

    with patch(f"{_MODULE}.logger"):
        assert latest_report_date(str(tmp_path)) is None
