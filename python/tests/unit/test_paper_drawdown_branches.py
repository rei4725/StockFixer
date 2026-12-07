"""paper_drawdown の失敗・空・tz・0 以下・NaN の枝（#2781）。今の動きを留める。

yf.Ticker は必ず差し替え、ネットに出ない。
"""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd
import pytest

from src.trading import paper_drawdown
from src.trading.paper_drawdown import (
    annualized_return,
    benchmark_closes,
    default_benchmark_close_loader,
    max_drawdown,
)


class _FakeTicker:
    def __init__(self, result: Any = None, error: Optional[Exception] = None) -> None:
        self._result = result
        self._error = error
        self.calls: list[dict[str, Any]] = []

    def history(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self._error is not None:
            raise self._error
        return self._result


def _patch_ticker(monkeypatch: pytest.MonkeyPatch, fake: _FakeTicker) -> list[str]:
    tickers: list[str] = []

    def _factory(ticker: str) -> _FakeTicker:
        tickers.append(ticker)
        return fake

    monkeypatch.setattr(paper_drawdown.yf, "Ticker", _factory)
    return tickers


# --- default_benchmark_close_loader ---


def test_loader_returns_none_when_history_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_ticker(monkeypatch, _FakeTicker(error=RuntimeError("network down")))
    assert default_benchmark_close_loader("^GSPC", "2026-10-01", "2026-10-10") is None


def test_loader_returns_none_when_history_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_ticker(monkeypatch, _FakeTicker(result=None))
    assert default_benchmark_close_loader("^GSPC", "2026-10-01", "2026-10-10") is None


def test_loader_returns_none_when_history_is_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_ticker(monkeypatch, _FakeTicker(result=pd.DataFrame()))
    assert default_benchmark_close_loader("^GSPC", "2026-10-01", "2026-10-10") is None


def test_loader_returns_none_without_close_column(monkeypatch: pytest.MonkeyPatch) -> None:
    df = pd.DataFrame({"Open": [1.0, 2.0]}, index=pd.bdate_range("2026-10-01", periods=2))
    _patch_ticker(monkeypatch, _FakeTicker(result=df))
    assert default_benchmark_close_loader("^GSPC", "2026-10-01", "2026-10-10") is None


def test_loader_normalizes_tz_aware_index_to_naive_day_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    idx = pd.DatetimeIndex(
        ["2026-10-01 09:30", "2026-10-02 15:00"],
    ).tz_localize("Asia/Tokyo")
    df = pd.DataFrame({"Close": [100.0, 101.0], "Open": [99.0, 100.0]}, index=idx)
    fake = _FakeTicker(result=df)
    tickers = _patch_ticker(monkeypatch, fake)

    closes = default_benchmark_close_loader("^N225", "2026-10-01", "2026-10-03")

    assert closes is not None
    assert closes.index.tz is None
    assert list(closes.index) == [pd.Timestamp("2026-10-01"), pd.Timestamp("2026-10-02")]
    assert list(closes) == [100.0, 101.0]
    assert tickers == ["^N225"]
    assert fake.calls == [{"start": "2026-10-01", "end": "2026-10-03", "auto_adjust": True}]


def test_loader_normalizes_naive_index_with_time(monkeypatch: pytest.MonkeyPatch) -> None:
    idx = pd.DatetimeIndex(["2026-10-01 16:00"])
    df = pd.DataFrame({"Close": [50.0]}, index=idx)
    _patch_ticker(monkeypatch, _FakeTicker(result=df))

    closes = default_benchmark_close_loader("^GSPC", "2026-10-01", "2026-10-02")

    assert closes is not None
    assert list(closes.index) == [pd.Timestamp("2026-10-01")]


# --- benchmark_closes ---


def _never_called(ticker: str, start: str, end: str) -> Optional[pd.Series]:
    raise AssertionError("loader must not be called")


def test_benchmark_closes_empty_index_gives_none_without_calling_loader() -> None:
    assert benchmark_closes(_never_called, "^GSPC", pd.DatetimeIndex([])) is None


def test_benchmark_closes_loader_exception_gives_none() -> None:
    def _raising(ticker: str, start: str, end: str) -> Optional[pd.Series]:
        raise RuntimeError("boom")

    index = pd.bdate_range("2026-10-01", periods=3)
    assert benchmark_closes(_raising, "^GSPC", index) is None


def test_benchmark_closes_loader_empty_series_gives_none() -> None:
    def _empty(ticker: str, start: str, end: str) -> Optional[pd.Series]:
        return pd.Series(dtype=float)

    index = pd.bdate_range("2026-10-01", periods=3)
    assert benchmark_closes(_empty, "^GSPC", index) is None


def test_benchmark_closes_drops_head_days_before_first_close() -> None:
    calls: list[tuple[str, str, str]] = []

    def _loader(ticker: str, start: str, end: str) -> Optional[pd.Series]:
        calls.append((ticker, start, end))
        # 10-01（木）と 10-02（金）の終値が無く、10-05（月）から始まる。逆順で返す
        return pd.Series(
            [12.0, 10.0],
            index=pd.DatetimeIndex(["2026-10-07", "2026-10-05"]),
        )

    index = pd.bdate_range("2026-10-01", periods=5)  # 10-01, 02, 05, 06, 07
    aligned = benchmark_closes(_loader, "^GSPC", index)

    assert aligned is not None
    assert list(aligned.index) == [
        pd.Timestamp("2026-10-05"),
        pd.Timestamp("2026-10-06"),
        pd.Timestamp("2026-10-07"),
    ]
    # 10-06 は前の終値で埋める
    assert list(aligned) == [10.0, 10.0, 12.0]
    # start は最初の日の 10 営業日前、end は最後の日の翌日
    assert calls == [("^GSPC", "2026-09-17", "2026-10-08")]


# --- max_drawdown / annualized_return ---


def _series(values: list[float]) -> pd.Series:
    return pd.Series(values, index=pd.bdate_range("2026-10-01", periods=len(values)))


@pytest.mark.parametrize("values", [[100.0, 0.0, 120.0], [100.0, -5.0, 120.0]])
def test_non_positive_values_give_none(values: list[float]) -> None:
    assert max_drawdown(_series(values)) is None
    assert annualized_return(_series(values)) is None


def test_all_nan_gives_none() -> None:
    values = _series([float("nan"), float("nan")])
    assert max_drawdown(values) is None
    assert annualized_return(values) is None


def test_max_drawdown_ignores_nan() -> None:
    # NaN を除くと 100, 80, 120: 80 / 100 - 1 = -0.2
    values = _series([100.0, float("nan"), 80.0, 120.0])
    assert max_drawdown(values) == pytest.approx(0.2)


def test_annualized_return_ignores_nan() -> None:
    # NaN を除くと 3 日（騰落 2）: (121 / 100) ** (252 / 2) - 1
    values = _series([100.0, float("nan"), 110.0, 121.0])
    assert annualized_return(values) == pytest.approx(1.21 ** (252 / 2) - 1)


def test_annualized_return_none_when_nan_leaves_single_value() -> None:
    values = _series([float("nan"), 100.0, float("nan")])
    assert annualized_return(values) is None
    assert max_drawdown(values) == 0.0
