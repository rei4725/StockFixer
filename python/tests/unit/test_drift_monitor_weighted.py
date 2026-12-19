"""ユニットテスト: スナップショットの週の Hit Rate を件数で重み付けする（#3623）"""

from __future__ import annotations

import pandas as pd

from src.prediction.drift_monitor import _weekly_from_snapshots


def _row(market: str, symbol: str, acc: float, n) -> dict:
    return {
        "week_start": "2026-12-07",
        "market": market,
        "symbol": symbol,
        "direction_accuracy": acc,
        "n_samples": n,
    }


def test_weighted_by_samples():
    # 5件で 0.6 と 1件で 0.0 → 3/6 = 0.5（単純平均なら 0.3）
    snap = pd.DataFrame([_row("jp", "A", 0.6, 5), _row("jp", "B", 0.0, 1)])
    weekly = _weekly_from_snapshots(snap)
    assert abs(weekly.loc[0, "hit_rate"] - 0.5) < 1e-9
    assert weekly.loc[0, "n_samples"] == 6
    assert weekly.loc[0, "n_symbols"] == 2


def test_weighted_by_samples_by_market():
    snap = pd.DataFrame(
        [
            _row("jp", "A", 0.6, 5),
            _row("jp", "B", 0.0, 1),
            _row("us", "C", 0.6, 5),
            _row("us", "D", 0.0, 1),
        ]
    )
    weekly = _weekly_from_snapshots(snap, by_market=True)
    assert len(weekly) == 2
    for _, row in weekly.iterrows():
        assert abs(row["hit_rate"] - 0.5) < 1e-9


def test_no_samples_column_keeps_simple_mean():
    snap = pd.DataFrame([_row("jp", "A", 0.6, 5), _row("jp", "B", 0.0, 1)]).drop(
        columns="n_samples"
    )
    weekly = _weekly_from_snapshots(snap)
    assert abs(weekly.loc[0, "hit_rate"] - 0.3) < 1e-9


def test_all_samples_missing_keeps_simple_mean():
    snap = pd.DataFrame([_row("jp", "A", 0.6, None), _row("jp", "B", 0.0, None)])
    weekly = _weekly_from_snapshots(snap)
    assert abs(weekly.loc[0, "hit_rate"] - 0.3) < 1e-9


def test_equal_samples_same_as_simple_mean():
    snap = pd.DataFrame([_row("jp", "A", 0.6, 5), _row("jp", "B", 0.2, 5)])
    weekly = _weekly_from_snapshots(snap)
    assert abs(weekly.loc[0, "hit_rate"] - 0.4) < 1e-9
