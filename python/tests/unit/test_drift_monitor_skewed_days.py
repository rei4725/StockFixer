"""ユニットテスト: 日ごとの予想の上げ率でも向きの片寄りを見る（#3539）

週の上げ率は線（0.1〜0.9）の内でも、予想の日ごとの上げ率が線の外の日が週の日の半分以上
ある週は、片寄りの週に数えて判定しない。
"""

from __future__ import annotations

from unittest.mock import patch

import pandas as pd
import pytest

from src.prediction.drift_monitor import _weekly_up_rates, check_weekly_hit_rate_drift

CURRENT = "2026-12-07"
PAST = ["2026-11-30", "2026-11-23", "2026-11-16", "2026-11-09"]
# JST の予想の日は predicted_at（UTC）の翌日。12-08〜12-11 の4日
SKEWED_DAYS = [("20261207_223000", 3), ("20261208_223000", 40), ("20261209_223000", 10)]
SKEWED_DAYS.append(("20261210_223000", 440))


def _runs(skewed_current: bool, markets=("jp", "us")) -> pd.DataFrame:
    rows = []
    for market in markets:
        for week in PAST:
            day = (pd.Timestamp(week) + pd.Timedelta(days=1)).strftime("%Y%m%d") + "_223000"
            rows.append((market, day, 500, 500, 1000))
        if skewed_current:
            for predicted_at, up in SKEWED_DAYS:
                rows.append((market, predicted_at, up, 500, 1000))
        else:
            for predicted_at, _ in SKEWED_DAYS:
                rows.append((market, predicted_at, 300, 500, 1000))
    return pd.DataFrame(rows, columns=["market", "predicted_at", "pred_up", "act_up", "n"])


def _hit_rates(by_market: bool) -> pd.DataFrame:
    weeks = [CURRENT] + PAST
    hits = [0.50, 0.65, 0.65, 0.65, 0.65]
    weekly = pd.DataFrame(
        {"week_start": weeks, "hit_rate": hits, "n_symbols": None, "n_samples": 4000}
    )
    if not by_market:
        return weekly
    return pd.concat([weekly.assign(market="jp"), weekly.assign(market="us")], ignore_index=True)[
        ["market", "week_start", "hit_rate", "n_symbols", "n_samples"]
    ]


def _check(runs: pd.DataFrame):
    def up_rates(horizon, model_name="production", by_market=False):
        frame = runs if by_market else runs.drop(columns="market")
        return _weekly_up_rates(frame, by_market=by_market)

    def direct(n_weeks, horizon, model_name="production", by_market=False):
        return _hit_rates(by_market)

    with patch(
        "src.prediction.drift_monitor.load_weekly_accuracy_snapshots",
        return_value=pd.DataFrame(),
    ), patch(
        "src.prediction.drift_monitor._load_weekly_hit_rates_direct", side_effect=direct
    ), patch(
        "src.prediction.drift_monitor._load_weekly_up_rates", side_effect=up_rates
    ):
        return check_weekly_hit_rate_drift(weeks=4, threshold=0.05)


def test_week_inside_band_but_mostly_skewed_days_is_not_judged():
    result = _check(_runs(skewed_current=True))

    # 週の値は 493/4000 で線の内
    assert result.current_predicted_up_rate == pytest.approx(493 / 4000)
    assert result.current_predicted_up_rate > 0.1
    assert result.drop_ratio >= 0.05
    assert result.is_drifted is False
    assert result.skip_reason == "予想の向きの片寄り"
    assert result.skewed_weeks == [CURRENT]
    for market in result.by_market:
        assert market.drop_ratio >= 0.05
        assert market.is_drifted is False
        assert market.skip_reason == "予想の向きの片寄り"
        assert market.skewed_weeks == [CURRENT]


def test_skewed_day_week_in_average_also_skips():
    """平均に入った週が日ごとに片寄っていても判定しない（市場ごとも同じ）。"""
    runs = _runs(skewed_current=False)
    shifted = runs.copy()
    past_day = "20261201_223000"  # JST 12-02（11-30 の週の線の内の日）
    shifted = shifted[shifted["predicted_at"] != past_day]
    extra = [
        (m, d, up, 500, 1000)
        for m in ("jp", "us")
        for d, up in [
            ("20261130_223000", 3),
            ("20261201_223000", 40),
            ("20261202_223000", 10),
            ("20261203_223000", 440),
        ]
    ]
    shifted = pd.concat([shifted, pd.DataFrame(extra, columns=shifted.columns)], ignore_index=True)

    result = _check(shifted)

    assert result.is_drifted is False
    assert result.skewed_weeks == ["2026-11-30"]
    for market in result.by_market:
        assert market.is_drifted is False
        assert market.skewed_weeks == ["2026-11-30"]


def test_days_inside_band_keep_judgement():
    result = _check(_runs(skewed_current=False))

    assert result.current_predicted_up_rate == pytest.approx(0.3)
    assert result.is_drifted is True
    assert result.skip_reason is None
    assert result.skewed_weeks == []
    for market in result.by_market:
        assert market.is_drifted is True
        assert market.skip_reason is None


def test_weekly_up_rates_counts_skewed_days_by_jst_day():
    weekly = _weekly_up_rates(_runs(skewed_current=True, markets=("jp",)), by_market=True)

    current = weekly[weekly["week_start"] == CURRENT].iloc[0]
    assert current["n_days"] == 4
    assert current["skewed_days"] == 3
    past = weekly[weekly["week_start"] == PAST[0]].iloc[0]
    assert past["n_days"] == 1
    assert past["skewed_days"] == 0


def test_less_than_half_skewed_days_is_judged():
    """線の外の日が週の日の半分より少なければ、今までどおり判定する。"""
    runs = _runs(skewed_current=False)
    runs.loc[runs["predicted_at"] == "20261207_223000", "pred_up"] = 3
    result = _check(runs)

    assert result.is_drifted is True
    assert result.skewed_weeks == []
