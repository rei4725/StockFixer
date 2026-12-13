"""判定の日足の取り方と週次の回のドル円の確かめ（#3182）のテスト。

週の表の CLI（--regime-weeks）が取りに行く期間と、週次の判定の回でドル円の終値が不正なときの
RuntimeError の文を確かめる。DB にも実の yfinance にも行かない。
"""

import sys
from datetime import datetime, timedelta
from io import StringIO
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import run_regime_leverage_trend

from src.trading.regime_leverage_strategy.service import run_regime_leverage_weekly_check


class _FakeAdapter:
    calls: list = []

    def get_stock_data(self, symbol, market, start_date, end_date):
        _FakeAdapter.calls.append((symbol, market, start_date, end_date))
        days = pd.bdate_range(end="2026-11-20", periods=260)
        close = pd.Series(np.linspace(100.0, 200.0, len(days)), index=days)
        return pd.DataFrame(
            {"Open": close, "High": close + 1.0, "Low": close - 1.0, "Close": close}
        )


def test_cli_regime_weeks_fetches_400_days_plus_weeks(monkeypatch):
    """開始の日は 今日 − (400 + 週の数×7) 暦日、終わりは今日。"""
    _FakeAdapter.calls = []
    monkeypatch.setattr(run_regime_leverage_trend, "YFinanceMarketDataAdapter", _FakeAdapter)
    monkeypatch.setattr(sys, "stdout", StringIO())
    monkeypatch.setattr(
        sys, "argv", ["run_regime_leverage_trend.py", "--regime-weeks", "5", "--format", "csv"]
    )

    before = datetime.now()
    run_regime_leverage_trend.main()
    after = datetime.now()

    assert len(_FakeAdapter.calls) == 1
    symbol, market, start_date, end_date = _FakeAdapter.calls[0]
    assert symbol == run_regime_leverage_trend.REGIME_LEVERAGE_SYMBOL
    assert market == "us"
    # 日付をまたいだ回でも落ちないよう、呼ぶ前と後の今日のどちらかに合えばよい
    expected = {
        ((now - timedelta(days=400 + 5 * 7)).strftime("%Y-%m-%d"), now.strftime("%Y-%m-%d"))
        for now in (before, after)
    }
    assert (start_date, end_date) in expected


def _weekly_port(fx_close: float) -> MagicMock:
    idx = pd.bdate_range("2025-01-01", periods=260)
    prices = pd.Series(np.linspace(400.0, 500.0, 260), index=idx)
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
    port = MagicMock()
    port.get_stock_data.return_value = df
    port.get_forex_data.return_value = pd.DataFrame(
        {"Close": [145.0, fx_close]}, index=[idx[-2], idx[-1]]
    )
    return port


@pytest.mark.parametrize("fx_close, shown", [(np.nan, "nan"), (0.0, "0.0"), (-1.0, "-1.0")])
def test_weekly_raises_same_message_when_usdjpy_close_is_bad(fx_close, shown):
    with (
        patch("src.trading.regime_leverage_strategy.service.insert_snapshot") as mock_insert,
        patch(
            "src.trading.regime_leverage_strategy.service.get_latest_snapshot",
            return_value=None,
        ),
        pytest.raises(
            RuntimeError,
            match=(
                r"^レジームレバレッジ戦略: ドル円の最終行の終値が不正のため判定を中止しました"
                rf"\(usdjpy_rate={shown}\)$"
            ),
        ),
    ):
        run_regime_leverage_weekly_check(_weekly_port(fx_close))

    mock_insert.assert_not_called()
