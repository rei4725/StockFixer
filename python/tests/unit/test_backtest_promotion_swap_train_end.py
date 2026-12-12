"""
仮の入れ替えで本番に置いた候補の締め日で、production の重なりを数えるテスト（#3157）

入れ替えた候補は締め日より前の行だけで学ぶので、その記録があれば締め日より前の取っておく日だけを
重なりに数える。週次の昇格や戻しで本番のファイルが替わったら、記録を使わず更新時刻で数える。
"""

import os
from datetime import datetime
from zoneinfo import ZoneInfo

from tests.unit import test_backtest_promotion_job as base
from tests.unit.test_backtest_promotion_job import _DATES

from src.orchestration.jobs import backtest_promotion_job as job
from src.prediction.backtest_promotion import state as st
from src.prediction.backtest_promotion.production_overlap import (
    record_swapped_train_end,
    swapped_train_end,
)

_UTC = ZoneInfo("UTC")
env = base.env


def _set_production_mtime(unified, when: datetime) -> None:
    ts = when.timestamp()
    for name in st.SWAP_PRODUCTION_NAMES:
        os.utime(unified / f"{name}.joblib", (ts, ts))


def test_swapped_candidate_with_cutoff_before_holdout_has_no_overlap(env):
    """入れ替えた夜の後に学んだ時刻があっても、取っておく日が全部締め日以後なら重なり0日。"""
    # 候補を学んで入れ替えたのは取っておく日の後（更新時刻だけで数えれば20日が重なる）
    _set_production_mtime(env["unified"], datetime(2026, 10, 30, tzinfo=_UTC))
    record_swapped_train_end(_DATES[0].strftime("%Y-%m-%d"))

    result = job.run_backtest_promotion()

    assert result["production_overlap_days"] == 0
    assert result["production_overlap_dates"] == []
    assert result["production_train_end_date"] == _DATES[0].strftime("%Y-%m-%d")
    assert result["outcome"] == "won"
    env["evaluate"].assert_called_once()


def test_swapped_candidate_counts_only_days_before_its_cutoff(env):
    _set_production_mtime(env["unified"], datetime(2026, 10, 30, tzinfo=_UTC))
    record_swapped_train_end(_DATES[3].strftime("%Y-%m-%d"))

    result = job.run_backtest_promotion()

    assert result["outcome"] == "not_comparable"
    assert result["production_overlap_dates"] == [d.strftime("%Y-%m-%d") for d in _DATES[:3]]


def test_record_is_ignored_after_production_is_replaced(env):
    """週次の昇格・戻しで本番のファイルが替わったら、今までどおり更新時刻の日より前を数える。"""
    _set_production_mtime(env["unified"], datetime(2026, 10, 1, tzinfo=_UTC))
    record_swapped_train_end(_DATES[0].strftime("%Y-%m-%d"))
    # 週次の昇格で、全部の行で学んだモデルが本番に入った
    for name in st.SWAP_PRODUCTION_NAMES:
        (env["unified"] / f"{name}.joblib").write_bytes(b"promoted-by-weekly")
    _set_production_mtime(env["unified"], datetime(2026, 10, 13, 12, 0, tzinfo=_UTC))

    assert swapped_train_end() is None
    result = job.run_backtest_promotion()

    assert result["outcome"] == "not_comparable"
    assert result["production_overlap_days"] == 7
    assert result["production_train_end_date"] is None
    env["evaluate"].assert_not_called()


def test_record_is_ignored_when_only_mtime_changes(env):
    _set_production_mtime(env["unified"], datetime(2026, 10, 1, tzinfo=_UTC))
    record_swapped_train_end(_DATES[0].strftime("%Y-%m-%d"))
    _set_production_mtime(env["unified"], datetime(2026, 10, 13, 12, 0, tzinfo=_UTC))

    assert swapped_train_end() is None


def test_no_record_means_none(env):
    assert swapped_train_end() is None


def test_swap_writes_candidate_cutoff_record(env):
    """勝って入れ替えた夜は、候補の締め日を本番のファイルと結びつけて残す。"""
    _set_production_mtime(env["unified"], datetime(2026, 10, 6, 23, 0, tzinfo=_UTC))

    result = job.run_backtest_promotion()

    assert result["swapped"] is True
    end = swapped_train_end()
    assert end is not None
    assert end.strftime("%Y-%m-%d") == result["cutoff"]
