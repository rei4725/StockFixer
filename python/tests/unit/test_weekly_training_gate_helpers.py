"""週次学習の影の比べの判定の部品4つを、dict を渡して直に確かめる（#3760）。"""

from typing import Optional
from unittest.mock import patch

import pytest

from src.orchestration.jobs.weekly_training import (
    _earlier_compared_record,
    _shadow_metrics_missing,
    _short_window_reason,
    _window_emptied_by_production_change,
)

_MIN_DAYS = 3
_BEFORE = "2026-12-12T17:00:00+00:00"
_AFTER = "2026-12-14T17:00:00+00:00"
_METRIC_KEYS = (
    "production_hit_rate",
    "production_sharpe",
    "challenger_hit_rate",
    "challenger_sharpe",
)


def _metrics(**overrides) -> dict:
    """4つの指標が揃った dict。0.0 は欠けではないので、わざと混ぜる。"""
    return {
        "production_hit_rate": 0.5,
        "production_sharpe": 0.0,
        "challenger_hit_rate": 0.0,
        "challenger_sharpe": -0.2,
        **overrides,
    }


def _record(**overrides) -> dict:
    """影の比べを済ませ、昇格もした前の回の記録。"""
    return {
        **_metrics(),
        "shadow_evaluated": True,
        "shadow_failed": False,
        "promoted": True,
        **overrides,
    }


def _earlier(record: Optional[dict], fresh: list[str]) -> Optional[dict]:
    with patch("src.prediction.shadow_record.load_weekly_shadow_record", return_value=record):
        return _earlier_compared_record(fresh)


# --- _short_window_reason ---


@pytest.mark.parametrize("window_days", [_MIN_DAYS, _MIN_DAYS - 1, None])
def test_jp_days_at_min_is_not_short(window_days):
    """jp の日数が下限ちょうどなら、和集合の日数によらず飛ばさない。"""
    result = {"window_days_jp": _MIN_DAYS, "window_days": window_days}
    assert _short_window_reason(result, _MIN_DAYS) is None


@pytest.mark.parametrize("jp_days", [_MIN_DAYS - 1, 0])
def test_jp_days_below_min_is_short_even_if_union_reaches_min(jp_days):
    result = {"window_days_jp": jp_days, "window_days": 5}
    assert _short_window_reason(result, _MIN_DAYS) == (
        f"window_too_short: window_days_jp={jp_days} < min_window_days=3 window_days=5"
    )


@pytest.mark.parametrize("result", [{"window_days": 2}, {"window_days": 2, "window_days_jp": None}])
def test_union_days_below_min_is_short_without_jp_days(result):
    assert _short_window_reason(result, _MIN_DAYS) == (
        "window_too_short: window_days=2 < min_window_days=3"
    )


def test_union_days_at_min_is_not_short_without_jp_days():
    assert _short_window_reason({"window_days": _MIN_DAYS}, _MIN_DAYS) is None


@pytest.mark.parametrize("result", [{}, {"window_days": None, "window_days_jp": None}])
def test_no_window_days_is_not_checked(result):
    assert _short_window_reason(result, _MIN_DAYS) is None


# --- _window_emptied_by_production_change ---


@pytest.mark.parametrize(
    ("trained_at", "changed_at", "window_days", "expected"),
    [
        pytest.param(_BEFORE, _AFTER, 0, True, id="changed-after-and-empty"),
        pytest.param(_BEFORE, _AFTER, 1, False, id="changed-after-but-one-day"),
        pytest.param(_BEFORE, _AFTER, None, False, id="changed-after-but-days-unknown"),
        pytest.param(_AFTER, _BEFORE, 0, False, id="changed-before"),
        pytest.param(_BEFORE, _BEFORE, 0, False, id="changed-at-same-time"),
        pytest.param(None, _AFTER, 0, False, id="trained-at-none"),
        pytest.param(_BEFORE, None, 0, False, id="changed-at-none"),
        pytest.param("not-a-time", _AFTER, 0, False, id="trained-at-unreadable"),
        pytest.param(_BEFORE, "not-a-time", 0, False, id="changed-at-unreadable"),
    ],
)
def test_window_emptied_by_production_change(trained_at, changed_at, window_days, expected):
    result = {
        "challenger_trained_at": trained_at,
        "production_changed_at": changed_at,
        "window_days": window_days,
    }
    assert _window_emptied_by_production_change(result) is expected


def test_window_without_times_is_not_emptied_by_production_change():
    assert _window_emptied_by_production_change({"window_days": 0}) is False


# --- _earlier_compared_record ---


def test_no_earlier_record_is_none():
    assert _earlier(None, ["challenger"]) is None


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"shadow_evaluated": False}, id="not-evaluated"),
        pytest.param({"shadow_failed": True}, id="failed"),
        *[pytest.param({key: None}, id=f"{key}-none") for key in _METRIC_KEYS],
    ],
)
def test_earlier_record_without_comparison_is_none(overrides):
    """ほかの条件はすべて満たすので、上書きした1つだけで None になる。"""
    assert _earlier(_record(**overrides), ["challenger"]) is None


def test_earlier_record_is_none_without_retrain_or_promotion():
    assert _earlier(_record(promoted=False), []) is None


@pytest.mark.parametrize(
    ("fresh", "promoted"),
    [
        pytest.param(["challenger"], False, id="retrained"),
        pytest.param([], True, id="promoted"),
    ],
)
def test_earlier_record_is_returned_after_retrain_or_promotion(fresh, promoted):
    record = _record(promoted=promoted)
    assert _earlier(record, fresh) is record


def test_unreadable_earlier_record_raises():
    """読めない記録は None にせず投げる（呼び手が上書きしないため。#2449）。"""
    with patch(
        "src.prediction.shadow_record.load_weekly_shadow_record",
        side_effect=ValueError("broken"),
    ):
        with pytest.raises(ValueError, match="broken"):
            _earlier_compared_record(["challenger"])


# --- _shadow_metrics_missing ---


def test_all_metrics_present_is_not_missing():
    """0.0 は値なので、欠けと数えない。"""
    assert _shadow_metrics_missing(_metrics()) is False


@pytest.mark.parametrize("key", _METRIC_KEYS)
def test_any_metric_none_is_missing(key):
    assert _shadow_metrics_missing(_metrics(**{key: None})) is True
