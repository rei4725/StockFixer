"""write_run_stats_record を直に呼ぶテスト（#3725）

置き場と日付の引数、groups の並び、空の回、書けない回の戻り値を確かめる。
"""

import json
import os
from collections import Counter
from datetime import datetime
from unittest.mock import patch
from zoneinfo import ZoneInfo

from src.prediction.prediction_run_stats import ClipFillCounts
from src.prediction.prediction_run_stats_record import write_run_stats_record

_RECORD = "src.prediction.prediction_run_stats_record"
# JST の 0 時台にして、UTC の日付（前日）でなく JST の日付が使われることも見る
_NOW = datetime(2026, 12, 20, 0, 30, tzinfo=ZoneInfo("Asia/Tokyo"))


def _read(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def test_returns_path_with_now_date_and_label(tmp_path):
    """戻り値は <out_dir>/<now の日付>_<label>.json で、中身の date と label が合う"""
    counts = {("us", 1): ClipFillCounts(total=2)}

    path = write_run_stats_record("unified", counts, out_dir=str(tmp_path), now=_NOW)

    assert path == os.path.join(str(tmp_path), "2026-12-20_unified.json")
    assert os.path.exists(path)
    data = _read(path)
    assert data["date"] == "2026-12-20"
    assert data["label"] == "unified"
    assert "recorded_at" in data


def test_groups_sorted_by_market_then_horizon(tmp_path):
    """counts を入れた順によらず、groups は (market, horizon) の順、filled_features は名前の順"""
    counts = {
        ("us", 1): ClipFillCounts(
            total=3,
            clipped_upper=1,
            clipped_lower=1,
            no_atr=1,
            fill_total=6,
            filled_symbols=2,
            filled_features=Counter({"feat_z": 1, "feat_a": 2, "feat_m": 3}),
        ),
        ("jp", 5): ClipFillCounts(total=1),
        ("jp", 1): ClipFillCounts(total=4, filled_features=Counter({"b": 1, "a": 1})),
    }

    path = write_run_stats_record("unified", counts, out_dir=str(tmp_path), now=_NOW)

    assert path is not None
    groups = _read(path)["groups"]
    assert [(g["market"], g["horizon"]) for g in groups] == [("jp", 1), ("jp", 5), ("us", 1)]
    assert list(groups[0]["filled_features"].keys()) == ["a", "b"]
    assert groups[1]["filled_features"] == {}
    us = groups[2]
    assert list(us["filled_features"].keys()) == ["feat_a", "feat_m", "feat_z"]
    assert us["filled_features"] == {"feat_a": 2, "feat_m": 3, "feat_z": 1}
    assert (
        us["total"],
        us["clipped_upper"],
        us["clipped_lower"],
        us["no_atr"],
        us["fill_total"],
        us["filled_symbols"],
    ) == (3, 1, 1, 1, 6, 2)


def test_empty_counts_writes_empty_groups(tmp_path):
    """空の counts でも、groups が空のリストのファイルを書き、パスを返す"""
    path = write_run_stats_record("challenger", {}, out_dir=str(tmp_path), now=_NOW)

    assert path == os.path.join(str(tmp_path), "2026-12-20_challenger.json")
    data = _read(path)
    assert data["groups"] == []
    assert data["label"] == "challenger"


def test_write_error_returns_none_and_logs_once(tmp_path):
    """write_json_atomic が例外でも外へ出さず None を返し、logger.error を1回呼ぶ"""
    counts = {("us", 1): ClipFillCounts(total=1)}

    with (
        patch(f"{_RECORD}.write_json_atomic", side_effect=OSError("disk full")),
        patch(f"{_RECORD}.logger") as mock_logger,
    ):
        path = write_run_stats_record("unified", counts, out_dir=str(tmp_path), now=_NOW)

    assert path is None
    mock_logger.error.assert_called_once()
    assert not os.path.exists(os.path.join(str(tmp_path), "2026-12-20_unified.json"))
