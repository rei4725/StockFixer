"""paper_equity_loaders._default_price_loader の欠けと日付のそろえを留めるテスト（#2782）。"""

from __future__ import annotations

from typing import Optional

import pandas as pd
import pytest

from src.trading import paper_equity_loaders


def _patch_ohlcv(
    monkeypatch: pytest.MonkeyPatch, df: Optional[pd.DataFrame]
) -> list[tuple[str, str]]:
    calls: list[tuple[str, str]] = []

    def fake(market: str, symbol: str) -> Optional[pd.DataFrame]:
        calls.append((market, symbol))
        return df

    monkeypatch.setattr(paper_equity_loaders, "load_raw_ohlcv", fake)
    return calls


@pytest.mark.parametrize(
    "df",
    [
        None,
        pd.DataFrame(),
        pd.DataFrame(
            {"Open": [100.0, 101.0]},
            index=pd.to_datetime(["2026-12-01", "2026-12-02"]),
        ),
    ],
    ids=["none", "empty", "no_close_column"],
)
def test_returns_none_when_ohlcv_missing(
    monkeypatch: pytest.MonkeyPatch, df: Optional[pd.DataFrame]
) -> None:
    calls = _patch_ohlcv(monkeypatch, df)

    assert paper_equity_loaders._default_price_loader("jp", "7203") is None
    assert calls == [("jp", "7203")]


def test_normalizes_naive_timestamps_to_day_start(monkeypatch: pytest.MonkeyPatch) -> None:
    df = pd.DataFrame(
        {"Open": [99.0, 100.0], "Close": [100.5, 101.5]},
        index=pd.to_datetime(["2026-12-01 15:00", "2026-12-02 15:00"]),
    )
    _patch_ohlcv(monkeypatch, df)

    series = paper_equity_loaders._default_price_loader("us", "AAPL")

    assert series is not None
    assert list(series.index) == [pd.Timestamp("2026-12-01"), pd.Timestamp("2026-12-02")]
    assert series.index.tz is None
    assert series.tolist() == [100.5, 101.5]
    assert series.name == "Close"


def test_tz_aware_index_drops_tz_keeping_wall_time(monkeypatch: pytest.MonkeyPatch) -> None:
    # tz_localize(None) は壁の時刻のまま tz を外す（UTC へ直さない）今の動きを留める
    idx = pd.DatetimeIndex(["2026-12-01 23:30", "2026-12-02 23:30"]).tz_localize("Asia/Tokyo")
    df = pd.DataFrame({"Close": [200.0, 201.0]}, index=idx)
    _patch_ohlcv(monkeypatch, df)

    series = paper_equity_loaders._default_price_loader("jp", "7203")

    assert series is not None
    assert list(series.index) == [pd.Timestamp("2026-12-01"), pd.Timestamp("2026-12-02")]
    assert series.index.tz is None
    assert series.tolist() == [200.0, 201.0]


def test_does_not_mutate_source_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    original_index = pd.to_datetime(["2026-12-01 15:00", "2026-12-02 15:00"])
    df = pd.DataFrame({"Close": [100.5, 101.5]}, index=original_index)
    _patch_ohlcv(monkeypatch, df)

    series = paper_equity_loaders._default_price_loader("us", "AAPL")

    assert series is not None
    series.iloc[0] = -1.0
    assert df["Close"].tolist() == [100.5, 101.5]
    assert list(df.index) == list(original_index)
    assert list(df["Close"].index) == list(original_index)
