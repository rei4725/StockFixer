"""jobs/common.py の JST の今日の判定と、今日の回の判定の読めない枝のテスト（#3133）。

本番のコンテナの時計は UTC で、UTC 15:00 で JST の日付が変わる。
"""

from datetime import datetime, timezone
from unittest.mock import patch

import pytest

from src.orchestration.jobs.accuracy_json import production_already_predicted_today
from src.orchestration.jobs.common import is_today_jst, today_jst_iso, today_jst_key


def _utc_clock(*args: int):
    """時計が UTC のコンテナの今を固定する。"""
    now = datetime(*args, tzinfo=timezone.utc)
    return patch("src.orchestration.jobs.common._local_now", return_value=now)


@pytest.mark.parametrize(
    ("clock", "key", "iso"),
    [
        ((2026, 12, 11, 14, 59, 59), "20261211", "2026-12-11"),
        ((2026, 12, 11, 15, 0, 0), "20261212", "2026-12-12"),
        ((2026, 12, 31, 15, 0, 0), "20270101", "2027-01-01"),
    ],
)
def test_today_jst_crosses_at_utc_1500(clock, key, iso):
    """UTC 14:59 までは同じ日、15:00 から JST の次の日になる。"""
    with _utc_clock(*clock):
        assert today_jst_key() == key
        assert today_jst_iso() == iso


@pytest.mark.parametrize("predicted_at", [None, "", "abc"])
def test_is_today_jst_false_when_unreadable(predicted_at):
    """読めない predicted_at は今日と見なさない。"""
    with _utc_clock(2026, 12, 11, 15, 0, 0):
        assert is_today_jst(predicted_at) is False


def test_is_today_jst_true_for_same_jst_day_utc_timestamp():
    """UTC の前の日付でも、同じ JST の日の回なら今日と見なす。"""
    with _utc_clock(2026, 12, 12, 1, 30, 0):
        assert is_today_jst("20261211_150000") is True
        assert is_today_jst("20261211_145959") is False


def test_production_already_predicted_today_false_on_load_error():
    """最新の時刻が読めない例外は外に出さず False を返す。"""
    with (
        _utc_clock(2026, 12, 12, 1, 30, 0),
        patch(
            "src.prediction.db.load_latest_prediction_timestamp",
            side_effect=RuntimeError("db down"),
        ),
    ):
        assert production_already_predicted_today() is False


def test_production_already_predicted_today_false_on_none():
    """最新の時刻が無ければ False を返す。"""
    with (
        _utc_clock(2026, 12, 12, 1, 30, 0),
        patch("src.prediction.db.load_latest_prediction_timestamp", return_value=None),
    ):
        assert production_already_predicted_today() is False
