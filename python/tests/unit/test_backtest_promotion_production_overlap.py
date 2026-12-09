"""
仮の入れ替えで、取っておく日のうち production の学習に入った日を数えるテスト（#2957）

production の学習の行の最後の日は、production のファイルの更新時刻（学んだ時刻）から引く。
重なりのある回は候補を学ばず、比べずに not_comparable にして版を記録しない。
"""

import os
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
from tests.unit import test_backtest_promotion_job as base
from tests.unit.test_backtest_promotion_job import _DATES, _VERSION, _read_json, _result_files

from src.orchestration.jobs import backtest_promotion_job as job
from src.prediction.backtest_promotion import state as st
from src.prediction.backtest_promotion.production_overlap import (
    overlap_dates,
    production_trained_at,
)

_UTC = ZoneInfo("UTC")
# 夜間ジョブのテストと同じ置き場と差し替え（fixture）
env = base.env


def _set_production_mtime(unified, when: datetime, names=None) -> None:
    ts = when.timestamp()
    for name in names or st.SWAP_PRODUCTION_NAMES:
        os.utime(unified / f"{name}.joblib", (ts, ts))


def test_overlap_counts_days_before_training_date_of_issue_case():
    """本番で起きた回: 2026-11-30T16:19 UTC に学んだ production と 11-09〜12-04 の20日。"""
    # 取っておく日は jp と us を合わせた日なので、jp の休場日（11-23）も入る
    days = [pd.Timestamp(d) for d in pd.bdate_range("2026-11-09", "2026-12-04")]
    trained_at = datetime(2026, 11, 30, 16, 19, tzinfo=_UTC)

    overlap = overlap_dates(days, trained_at)

    assert len(days) == 20
    assert overlap[0] == "2026-11-09"
    assert overlap[-1] == "2026-11-27"
    assert len(overlap) == 15


def test_day_of_training_date_and_after_is_not_counted():
    """学んだ日の UTC の日付の行は、y（次の足の終値）がまだ無いので学習に入らない。"""
    days = [pd.Timestamp("2026-10-05"), pd.Timestamp("2026-10-06"), pd.Timestamp("2026-10-07")]

    assert overlap_dates(days, datetime(2026, 10, 6, 23, 59, tzinfo=_UTC)) == ["2026-10-05"]
    assert overlap_dates(days, datetime(2026, 10, 5, 0, 0, tzinfo=_UTC)) == []


def test_production_trained_at_uses_newest_production_file(env):
    old = datetime(2026, 9, 1, tzinfo=_UTC)
    new = datetime(2026, 10, 10, 12, 0, tzinfo=_UTC)
    _set_production_mtime(env["unified"], old)
    _set_production_mtime(env["unified"], new, names=[st.SWAP_PRODUCTION_NAMES[1]])

    assert production_trained_at() == new


def test_overlapping_holdout_is_not_comparable_and_version_not_marked(env):
    # 取っておく日は 2026-10-06〜10-25。production は 10-13 に学んだ → 10-06〜10-12 の7日が重なる
    _set_production_mtime(env["unified"], datetime(2026, 10, 13, 12, 0, tzinfo=_UTC))

    result = job.run_backtest_promotion()

    assert result["outcome"] == "not_comparable"
    assert result["production_overlap_days"] == 7
    assert result["production_overlap_dates"] == [d.strftime("%Y-%m-%d") for d in _DATES[:7]]
    assert result["production_trained_at"].startswith("2026-10-13T12:00:00")
    # 重なった日で勝ち負けを決めない: 候補を学ばず、比べない
    env["train"].assert_not_called()
    env["evaluate"].assert_not_called()
    assert result["evaluation"] is None
    assert result["swapped"] is False
    # 版を記録せず、重なりが抜けた夜に比べ直す
    assert st.load_state().last_evaluated_version is None
    data = _read_json(_result_files(env)[0])
    assert data["outcome"] == "not_comparable"
    assert data["production_overlap_days"] == 7
    assert env["result"].call_args[0][0]["outcome"] == "not_comparable"


def test_overlap_also_blocks_forced_run(env):
    _set_production_mtime(env["unified"], datetime(2026, 10, 30, tzinfo=_UTC))

    result = job.run_backtest_promotion(force=True)

    assert result["outcome"] == "not_comparable"
    assert result["production_overlap_days"] == 20
    env["evaluate"].assert_not_called()


def test_non_overlapping_holdout_is_judged_as_before(env):
    """production を取っておく日の先頭の日に学んだ回は重ならず、今までどおり勝ちで入れ替える。"""
    _set_production_mtime(env["unified"], datetime(2026, 10, 6, 23, 0, tzinfo=_UTC))

    result = job.run_backtest_promotion()

    assert result["outcome"] == "won"
    assert result["swapped"] is True
    assert result["production_overlap_days"] == 0
    assert result["production_overlap_dates"] == []
    env["evaluate"].assert_called_once()
    assert env["evaluate"].call_args.kwargs["cutoff_dates"] == _DATES
    assert st.load_state().last_evaluated_version == _VERSION
    data = _read_json(_result_files(env)[0])
    assert data["production_overlap_days"] == 0


def test_non_overlapping_loss_is_still_lost(env):
    from tests.unit.test_backtest_promotion_job import _evaluation

    env["evaluate"].return_value = _evaluation(won=False)

    result = job.run_backtest_promotion()

    assert result["outcome"] == "lost"
    assert result["production_overlap_days"] == 0
    assert st.load_state().last_evaluated_version == _VERSION
