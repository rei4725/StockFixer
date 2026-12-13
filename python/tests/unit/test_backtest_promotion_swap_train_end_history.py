"""
仮の入れ替えの締め日を、本番のファイルの印ごとに新しい数件として残すテスト（#3170）

見張りの戻しや _undo_swap で前に入れ替えた候補の印に戻ったときも、その候補の締め日で
重なりを数える。どの記録の印にも合わないときは更新時刻で数え、記録が読めないときは None に倒す。
"""

import json
import os
from datetime import datetime
from zoneinfo import ZoneInfo

from tests.unit import test_backtest_promotion_job as base
from tests.unit.test_backtest_promotion_job import _DATES

from src.orchestration.jobs import backtest_promotion_job as job
from src.prediction.backtest_promotion import production_overlap as po
from src.prediction.backtest_promotion import state as st
from src.prediction.backtest_promotion.production_overlap import (
    record_swapped_train_end,
    swapped_train_end,
)

_UTC = ZoneInfo("UTC")
env = base.env


def _day(i: int) -> str:
    return _DATES[i].strftime("%Y-%m-%d")


def _place_candidate(unified, label: str, when: datetime) -> None:
    """候補のファイルを label の中身で置き、学んだ時刻を when にする。"""
    ts = when.timestamp()
    for cand in st.CANDIDATE_NAMES:
        path = unified / f"{cand}.joblib"
        path.write_bytes(f"{label} {cand}".encode())
        os.utime(path, (ts, ts))


def _swap(unified, label: str, when: datetime, train_end: str) -> list[str]:
    _place_candidate(unified, label, when)
    backups = st.swap_in_candidate()
    record_swapped_train_end(train_end)
    return backups


def test_restore_to_previous_candidate_uses_its_cutoff(env):
    """A を入れ替え、B を入れ替え、戻しで A に戻ったら A の締め日より前だけを数える。"""
    unified = env["unified"]
    _swap(unified, "A", datetime(2026, 10, 30, tzinfo=_UTC), _day(3))
    backups_b = _swap(unified, "B", datetime(2026, 10, 31, tzinfo=_UTC), _day(0))

    st.restore_backups(backups_b)

    end = swapped_train_end()
    assert end is not None
    assert end.strftime("%Y-%m-%d") == _day(3)
    result = job.run_backtest_promotion()
    assert result["production_train_end_date"] == _day(3)
    assert result["production_overlap_dates"] == [_day(i) for i in range(3)]
    assert result["outcome"] == "not_comparable"


def test_unmatched_marks_fall_back_to_mtime(env):
    """記録が何件あっても、どの印にも合わなければ更新時刻の日より前を数える。"""
    unified = env["unified"]
    _swap(unified, "A", datetime(2026, 10, 30, tzinfo=_UTC), _day(3))
    _swap(unified, "B", datetime(2026, 10, 31, tzinfo=_UTC), _day(0))
    # 週次の昇格・手で流す学習で、全部の行で学んだモデルが本番に入った
    ts = datetime(2026, 10, 13, 12, 0, tzinfo=_UTC).timestamp()
    for name in st.SWAP_PRODUCTION_NAMES:
        path = unified / f"{name}.joblib"
        path.write_bytes(b"promoted-by-weekly")
        os.utime(path, (ts, ts))

    assert swapped_train_end() is None
    result = job.run_backtest_promotion()
    assert result["production_train_end_date"] is None
    assert result["production_overlap_days"] == 7
    assert result["outcome"] == "not_comparable"


def test_record_keeps_only_newest_entries(env):
    unified = env["unified"]
    for i in range(po.SWAP_TRAIN_END_KEEP + 2):
        _swap(unified, f"C{i}", datetime(2026, 10, 20 + i, tzinfo=_UTC), _day(i % 5))

    with open(unified / "swap_train_end.json", encoding="utf-8") as f:
        data = json.load(f)
    assert len(data["entries"]) == po.SWAP_TRAIN_END_KEEP
    last = po.SWAP_TRAIN_END_KEEP + 1
    assert data["entries"][-1]["train_end_date"] == _day(last % 5)


def test_old_single_entry_format_is_still_read(env):
    """古い1件の形の記録も読み、印が合えば締め日を返す。"""
    unified = env["unified"]
    _place_candidate(unified, "A", datetime(2026, 10, 30, tzinfo=_UTC))
    st.swap_in_candidate()
    old = {"train_end_date": _day(2), "production": po._production_fingerprint()}
    (unified / "swap_train_end.json").write_text(json.dumps(old), encoding="utf-8")

    end = swapped_train_end()
    assert end is not None
    assert end.strftime("%Y-%m-%d") == _day(2)

    # 古い形の上に新しく記録しても、古い分を残して足す
    _swap(unified, "B", datetime(2026, 10, 31, tzinfo=_UTC), _day(0))
    with open(unified / "swap_train_end.json", encoding="utf-8") as f:
        data = json.load(f)
    assert [e["train_end_date"] for e in data["entries"]] == [_day(2), _day(0)]


def test_broken_record_falls_back_to_none(env):
    unified = env["unified"]
    path = unified / "swap_train_end.json"
    for broken in ("{not json", '"text"', "[1, 2]", '{"entries": "x"}', '{"entries": [1]}'):
        path.write_text(broken, encoding="utf-8")
        assert swapped_train_end() is None, broken


def test_broken_record_is_replaced_on_next_swap(env):
    """壊れた記録の上でも入れ替えの記録は書け、その締め日を返す。"""
    unified = env["unified"]
    (unified / "swap_train_end.json").write_text("{not json", encoding="utf-8")

    _swap(unified, "A", datetime(2026, 10, 30, tzinfo=_UTC), _day(1))

    end = swapped_train_end()
    assert end is not None
    assert end.strftime("%Y-%m-%d") == _day(1)
