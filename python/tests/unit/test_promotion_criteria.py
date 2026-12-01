"""ユニットテスト: 昇格ゲートの I/O の無い判定の部品（#2414）

_hit_rate_criterion の3つの道を、evaluate_promotion を通さず DB の patch なしで確かめる。
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.prediction import promotion_gate
from src.prediction.promotion_criteria import _HIT_RATE_FLOOR, _hit_rate_criterion, _wf_mean


def test_hit_rate_floor_value() -> None:
    assert _HIT_RATE_FLOOR == 0.50


def test_promotion_gate_reexports_same_objects() -> None:
    assert promotion_gate._wf_mean is _wf_mean
    assert promotion_gate._hit_rate_criterion is _hit_rate_criterion
    assert promotion_gate._HIT_RATE_FLOOR == _HIT_RATE_FLOOR


def test_hit_rate_minus_majority_path() -> None:
    """両モデルの差を測れるときは、shadow の差が current の差以上かで判定する。"""
    shadow = {"hit_rate_minus_majority": 0.03, "daily_rank_corr": 0.1}
    current = {"hit_rate_minus_majority": 0.02, "daily_rank_corr": 0.05}
    c = _hit_rate_criterion(0.45, None, shadow, current, False)
    assert c == {
        "shadow": 0.45,
        "rule": "hit_rate_minus_majority",
        "threshold": 0.02,
        "shadow_minus_majority": 0.03,
        "current_minus_majority": 0.02,
        "shadow_daily_rank_corr": 0.1,
        "current_daily_rank_corr": 0.05,
        "passed": True,
    }

    lower = _hit_rate_criterion(0.9, None, {"hit_rate_minus_majority": 0.01}, current, False)
    assert lower["rule"] == "hit_rate_minus_majority"
    assert lower["passed"] is False


def test_floor_path_when_edge_missing() -> None:
    """差を測れないときは的中率 >= 0.50 の線に戻す。"""
    c = _hit_rate_criterion(0.50, None, {}, {"hit_rate_minus_majority": 0.02}, False)
    assert c["rule"] == "floor"
    assert c["floor"] == 0.50
    assert c["passed"] is True
    assert "current" not in c
    assert "threshold" not in c

    below = _hit_rate_criterion(0.49, None, {}, {}, False)
    assert below["rule"] == "floor"
    assert below["passed"] is False


def test_floor_path_wf_not_comparable_requires_current() -> None:
    """WF を比べられないときは、線に加えて current 以上も求め、current を並べる。"""
    ok = _hit_rate_criterion(0.60, 0.55, {}, {}, True)
    assert ok["rule"] == "floor"
    assert ok["passed"] is True
    assert ok["current"] == 0.55

    worse = _hit_rate_criterion(0.60, 0.65, {}, {}, True)
    assert worse["passed"] is False
    assert worse["current"] == 0.65

    unknown = _hit_rate_criterion(0.60, None, {}, {}, True)
    assert unknown["passed"] is False
    assert unknown["current"] is None


def test_shadow_hit_rate_missing_fails() -> None:
    c = _hit_rate_criterion(None, 0.5, {}, {}, True)
    assert c["passed"] is False
    assert "rule" not in c
    assert c["current"] == 0.5


def test_wf_mean_filters_by_model() -> None:
    df = pd.DataFrame({"model_name": ["a", "a", "b"], "total_return": [0.1, 0.3, 9.0]})
    assert _wf_mean(df, "a", "total_return") == pytest.approx(0.2)
    assert _wf_mean(df, "c", "total_return") is None
