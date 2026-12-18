"""judge_rollback の上げ率の当たりを、市場と取引日ごとの上げ率でも見るテスト（#3556）。"""

import pandas as pd

from src.orchestration.jobs.backtest_promotion_watch import _daily_up_rates
from src.prediction.backtest_promotion.judge import judge_rollback
from src.prediction.baseline_metrics import baseline_metrics

BT_CAND = {"hit_rate_minus_majority": 0.0}
OLD_BETTER = {"hit_rate_minus_majority": 0.1, "daily_rank_corr": 0.1}
DAYS = ["2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27", "2026-11-30"]


def _rows(rates_by_key: dict[str, float], n: int) -> pd.DataFrame:
    """「市場:取引日」ごとに n 銘柄の行。上げの割合は rates_by_key の値（0.0 か 1.0）。"""
    frames = []
    for key, rate in rates_by_key.items():
        market = key.split(":")[0]
        pred = [0.01 if rate >= 0.5 else -0.01] * n
        actual = [0.01 if i % 2 == 0 else -0.01 for i in range(n)]
        frames.append(
            pd.DataFrame(
                {
                    "date": key,
                    "market": market,
                    "symbol": [f"S{i}" for i in range(n)],
                    "predicted_ratio": pred,
                    "actual_ratio": actual,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _skew_reasons(triggered: list[str]) -> list[str]:
    return [t for t in triggered if "上がる予想の割合" in t]


def test_three_down_days_and_two_up_days_trigger_up_rate_skew():
    rates = {f"jp:{d}": r for d, r in zip(DAYS, [0.0, 0.0, 0.0, 1.0, 1.0])}
    rows = _rows(rates, 40)
    live = {**baseline_metrics(rows), "daily_rank_corr": 0.05, "hit_rate_minus_majority": 0.0}
    assert abs(live["predicted_up_rate"] - 0.4) < 1e-9
    daily = _daily_up_rates(rows)
    assert daily == rates
    d = judge_rollback(live, BT_CAND, OLD_BETTER, None, daily)
    reasons = _skew_reasons(d.triggered)
    assert len(reasons) == 1 and "5/5" in reasons[0]
    assert d.rollback is True


def test_jp_all_up_and_us_all_down_triggers():
    rates = {f"jp:{d}": 1.0 for d in DAYS}
    rates.update({f"us:{d}": 0.0 for d in DAYS})
    jp = _rows({k: v for k, v in rates.items() if k.startswith("jp:")}, 30)
    us = _rows({k: v for k, v in rates.items() if k.startswith("us:")}, 50)
    rows = pd.concat([jp, us], ignore_index=True)
    live = {**baseline_metrics(rows), "daily_rank_corr": 0.05, "hit_rate_minus_majority": 0.0}
    assert 0.1 <= live["predicted_up_rate"] <= 0.9
    d = judge_rollback(live, BT_CAND, OLD_BETTER, None, _daily_up_rates(rows))
    reasons = _skew_reasons(d.triggered)
    assert len(reasons) == 1 and "10/10" in reasons[0]


def test_two_skewed_days_out_of_five_do_not_trigger():
    daily = {f"jp:{d}": r for d, r in zip(DAYS, [0.0, 1.0, 0.5, 0.5, 0.5])}
    live = {"hit_rate_minus_majority": 0.0, "daily_rank_corr": 0.05, "predicted_up_rate": 0.5}
    d = judge_rollback(live, BT_CAND, OLD_BETTER, None, daily)
    assert d.triggered == []
    assert d.rollback is False


def test_pooled_skew_is_reported_once_even_with_daily_rates():
    daily = {f"jp:{d}": 1.0 for d in DAYS}
    live = {"hit_rate_minus_majority": 0.0, "daily_rank_corr": 0.05, "predicted_up_rate": 1.0}
    d = judge_rollback(live, BT_CAND, OLD_BETTER, None, daily)
    assert len(_skew_reasons(d.triggered)) == 1


def test_daily_up_rates_skip_rows_without_both_ratios():
    rows = pd.DataFrame(
        {
            "date": ["jp:2026-11-24"] * 3 + ["jp:2026-11-25"],
            "predicted_ratio": [0.01, -0.01, 0.02, None],
            "actual_ratio": [0.01, 0.01, None, 0.01],
        }
    )
    assert _daily_up_rates(rows) == {"jp:2026-11-24": 0.5}
