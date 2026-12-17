"""発注の判定の5日の平均の部品の、足が欠けた日の枝を直に確かめる（#3480）。"""

from datetime import datetime, timezone
from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.trading.execution import params

# 2026-11-23 09:25 JST = 00:25 UTC。jp の引けの前
_JP_BEFORE_CLOSE = datetime(2026, 11, 23, 0, 25, tzinfo=timezone.utc)

_DATES = pd.to_datetime(
    ["2026-11-13", "2026-11-16", "2026-11-17", "2026-11-18", "2026-11-19", "2026-11-20"]
)
_VOLUME = [900_000.0, 1_000_000.0, 1_100_000.0, 1_200_000.0, 1_300_000.0, 1_400_000.0]
_HIGH = [105.0, 106.0, 107.0, 108.0, 109.0, 110.0]
_LOW = [95.0, 96.0, 97.0, 98.0, 99.0, 100.0]
_CLOSE = [100.0, 101.0, 102.0, 103.0, 104.0, 105.0]


def _closed_hist() -> pd.DataFrame:
    return pd.DataFrame(
        {"Volume": _VOLUME, "High": _HIGH, "Low": _LOW, "Close": _CLOSE},
        index=pd.DatetimeIndex(_DATES),
    )


def _today_only_hist() -> pd.DataFrame:
    return pd.DataFrame(
        {"Volume": [50_000.0], "High": [105.5], "Low": [105.0], "Close": [105.2]},
        index=pd.DatetimeIndex([pd.Timestamp("2026-11-23")]),
    )


def _market_data(hist: pd.DataFrame) -> MagicMock:
    md = MagicMock()
    md.get_ohlcv.return_value = hist
    return md


def _set_now(monkeypatch: pytest.MonkeyPatch, utc: datetime) -> None:
    monkeypatch.setattr(params, "_utcnow", lambda: utc)


def _ratios(high: list[float], low: list[float], close: list[float]) -> list[float]:
    return [(h - l) / c for h, l, c in zip(high, low, close)]


# --- _drop_unclosed_rows ---


def test_drop_unknown_market_returns_hist_as_is(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_now(monkeypatch, _JP_BEFORE_CLOSE)
    hist = _today_only_hist()
    assert params._drop_unclosed_rows(hist, "xx") is hist


def test_drop_empty_hist_returns_hist_as_is(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_now(monkeypatch, _JP_BEFORE_CLOSE)
    hist = pd.DataFrame(columns=["Volume", "High", "Low", "Close"])
    assert params._drop_unclosed_rows(hist, "jp") is hist


@pytest.mark.filterwarnings("ignore:Could not infer format")
def test_drop_unparseable_index_returns_hist_as_is(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_now(monkeypatch, _JP_BEFORE_CLOSE)
    hist = pd.DataFrame({"Volume": [1.0, 2.0]}, index=["not-a-date", "also-not"])
    assert params._drop_unclosed_rows(hist, "jp") is hist


def test_drop_after_close_returns_hist_as_is(monkeypatch: pytest.MonkeyPatch) -> None:
    # 16:00 JST = 07:00 UTC。jp の引けの後
    _set_now(monkeypatch, datetime(2026, 11, 23, 7, 0, tzinfo=timezone.utc))
    hist = _today_only_hist()
    assert params._drop_unclosed_rows(hist, "jp") is hist


# --- _load_execution_metrics ---


def test_load_without_market_data_returns_none() -> None:
    assert params._load_execution_metrics("jp", "7203", None) == (None, None)


def test_load_empty_hist_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_now(monkeypatch, _JP_BEFORE_CLOSE)
    md = _market_data(pd.DataFrame(columns=["Volume", "High", "Low", "Close"]))
    assert params._load_execution_metrics("jp", "7203", md) == (None, None)


def test_load_only_today_bar_before_close_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_now(monkeypatch, _JP_BEFORE_CLOSE)
    md = _market_data(_today_only_hist())
    assert params._load_execution_metrics("jp", "7203", md) == (None, None)


def test_load_without_volume_column_avg_volume_none(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_now(monkeypatch, _JP_BEFORE_CLOSE)
    hist = _closed_hist().drop(columns=["Volume"])
    avg_volume, spread = params._load_execution_metrics("jp", "7203", _market_data(hist))
    assert avg_volume is None
    assert spread == pytest.approx(sum(_ratios(_HIGH, _LOW, _CLOSE)[-5:]) / 5)


def test_load_non_numeric_volume_avg_volume_none(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_now(monkeypatch, _JP_BEFORE_CLOSE)
    hist = _closed_hist()
    hist["Volume"] = ["n/a"] * len(hist)
    avg_volume, spread = params._load_execution_metrics("jp", "7203", _market_data(hist))
    assert avg_volume is None
    assert spread is not None


def test_load_without_high_column_spread_none(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_now(monkeypatch, _JP_BEFORE_CLOSE)
    hist = _closed_hist().drop(columns=["High"])
    avg_volume, spread = params._load_execution_metrics("jp", "7203", _market_data(hist))
    assert avg_volume == pytest.approx(sum(_VOLUME[-5:]) / 5)
    assert spread is None


def test_load_zero_close_row_excluded_from_spread(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_now(monkeypatch, _JP_BEFORE_CLOSE)
    hist = _closed_hist()
    close = list(_CLOSE)
    close[-1] = 0.0
    hist["Close"] = close
    avg_volume, spread = params._load_execution_metrics("jp", "7203", _market_data(hist))
    # 直近5本のうち Close が0の最後の行を外した4本の平均
    expected = sum(_ratios(_HIGH, _LOW, _CLOSE)[-5:-1]) / 4
    assert spread == pytest.approx(expected)
    assert avg_volume == pytest.approx(sum(_VOLUME[-5:]) / 5)


def test_load_all_zero_close_spread_none(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_now(monkeypatch, _JP_BEFORE_CLOSE)
    hist = _closed_hist()
    hist["Close"] = [0.0] * len(hist)
    avg_volume, spread = params._load_execution_metrics("jp", "7203", _market_data(hist))
    assert avg_volume is not None
    assert spread is None
