"""指数の流れの戦略の週の段が、米国の引け前に取った当日の足を最後の終値に使わない（#3805）。

yfinance の取得（yf_client.download）と引けの判定の時刻（bar_close._utcnow）を差し替え、
本番の取得の道 _fetch_daily を通して段を流す。
"""

import json
from datetime import date, datetime, timezone
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.orchestration.jobs.index_strategies_stage import run_index_strategies_backtest_stage

_TODAY = date(2026, 12, 19)  # 土曜（日本時間）
_FRIDAY = "2026-12-18"
_TICKERS = ("QQQ", "SPY", "TQQQ", "SHY", "^IRX")
# 金曜 13:00 ET（冬時間）= 18:00 UTC。土曜 03:00 の日本時間の段と同じ時刻で、引けの前
_BEFORE_CLOSE = datetime(2026, 12, 18, 18, 0, tzinfo=timezone.utc)
# 金曜 16:30 ET = 21:30 UTC。引けの後
_AFTER_CLOSE = datetime(2026, 12, 18, 21, 30, tzinfo=timezone.utc)


def _download(ticker, *, start=None, end=None, auto_adjust=True, **_kwargs):
    """金曜の足まで返す取得（場中に取ると金曜の足は途中の値）。"""
    index = pd.bdate_range(end=_FRIDAY, periods=600)
    rng = np.random.default_rng(sum(map(ord, ticker)))
    close = 100 * np.exp(np.linspace(0, 0.5, 600) + rng.normal(0, 0.01, 600).cumsum())
    if ticker == "^IRX":
        close = np.full(600, 4.0)
    return pd.DataFrame(
        {"Open": close * 0.999, "High": close * 1.01, "Low": close * 0.99, "Close": close},
        index=index,
    )


def _run(tmp_path, now_utc):
    calls = []

    def download(ticker, **kwargs):
        calls.append(ticker)
        return _download(ticker, **kwargs)

    with (
        patch("src.market_data.yf_client.download", side_effect=download),
        patch("src.market_data.bar_close._utcnow", return_value=now_utc),
    ):
        path = run_index_strategies_backtest_stage(today=_TODAY, output_dir=str(tmp_path))
    assert path is not None
    with open(path, encoding="utf-8") as f:
        return json.load(f), calls


def test_before_us_close_drops_todays_bar(tmp_path):
    report, calls = _run(tmp_path, _BEFORE_CLOSE)

    assert set(calls) == set(_TICKERS)
    assert report["period"]["end"] == "2026-12-17"
    assert report["period"]["trading_days"] == 599
    assert report["rows"]["QQQ"] == 599


def test_after_us_close_keeps_todays_bar(tmp_path):
    report, _calls = _run(tmp_path, _AFTER_CLOSE)

    assert report["period"]["end"] == _FRIDAY
    assert report["period"]["trading_days"] == 600
    assert report["rows"]["QQQ"] == 600


def test_before_close_drops_todays_bar_for_every_ticker():
    from src.orchestration.jobs.index_strategies_stage import _fetch_daily

    with (
        patch("src.market_data.yf_client.download", side_effect=_download),
        patch("src.market_data.bar_close._utcnow", return_value=_BEFORE_CLOSE),
    ):
        frames = {t: _fetch_daily(t, "1999-03-10", "2026-12-20") for t in _TICKERS}

    for ticker, frame in frames.items():
        assert frame.index[-1] == pd.Timestamp("2026-12-17"), ticker


def test_all_bars_unclosed_fails_stage_without_raising(tmp_path):
    def today_only(ticker, **_kwargs):
        return _download(ticker).iloc[-1:]

    with (
        patch("src.market_data.yf_client.download", side_effect=today_only),
        patch("src.market_data.bar_close._utcnow", return_value=_BEFORE_CLOSE),
    ):
        path = run_index_strategies_backtest_stage(today=_TODAY, output_dir=str(tmp_path))

    assert path is None
