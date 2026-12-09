"""仮の入れ替えの結果の JSON が同じ秒の名前と重なったときの番号の枝のテスト（#2864）。

_write_result は started から YYYYMMDD_HHMMSS.json の名前を作り、同じ名前があれば
_2・_3 と番号を足して、前の回の記録を上書きしない。
"""

import json
from datetime import datetime
from zoneinfo import ZoneInfo

from src.orchestration.jobs import backtest_promotion_job as job

_STARTED = datetime(2026, 12, 9, 2, 0, 5, tzinfo=ZoneInfo("Asia/Tokyo"))
_STAMP = "20261209_020005"


def _result(n: int) -> dict:
    return {"outcome": job.SKIPPED, "lock_timeout": True, "reason": f"回{n}", "result_path": None}


def test_same_started_three_times_keeps_earlier_records(monkeypatch, tmp_path):
    folder = tmp_path / "backtest_promotion"
    monkeypatch.setattr(job, "results_dir", lambda: folder)

    results = [_result(i) for i in (1, 2, 3)]
    paths = []
    first_bytes = None
    for i, result in enumerate(results):
        paths.append(job._write_result(result, _STARTED))
        if i == 0:
            first_bytes = (folder / f"{_STAMP}.json").read_bytes()
        else:
            # (2) 1回目のファイルの中身は2回目・3回目で変わらない
            assert (folder / f"{_STAMP}.json").read_bytes() == first_bytes

    # (1) 名前が <stamp>.json・<stamp>_2.json・<stamp>_3.json になる
    expected = [folder / f"{_STAMP}.json", folder / f"{_STAMP}_2.json", folder / f"{_STAMP}_3.json"]
    assert sorted(p.name for p in folder.iterdir()) == sorted(p.name for p in expected)

    # (3) 返したパスと result["result_path"] が書いたファイルと一致する
    for result, path, want in zip(results, paths, expected):
        assert path == str(want)
        assert result["result_path"] == str(want)
        with open(want, encoding="utf-8") as f:
            saved = json.load(f)
        assert saved["reason"] == result["reason"]
        assert saved["result_path"] == str(want)

    with open(expected[0], encoding="utf-8") as f:
        assert json.load(f)["reason"] == "回1"
