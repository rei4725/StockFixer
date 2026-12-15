"""採点の飛ばしと付け直しの流れの表が、読み込みを寄せる前と同じ表を返すことのテスト（#3336）。

期待値は、寄せる前の accuracy_skip_trend と accuracy_rescore_trend の本文で固定した値である。
"""

import json

import pandas as pd

from src.reporting.accuracy_rescore_trend import load_accuracy_rescore_trend
from src.reporting.accuracy_skip_trend import load_accuracy_skip_trend

_REASONS = ["skipped_足なし", "skipped_理由C", "skipped_理由B"]


def _fill(tmp_path) -> None:
    records = {
        "2026-12-02_unified.json": {
            "horizon": 5,
            "loaded": 20,
            "scored": 18,
            "saved": 17,
            "seen": 19,
            "fixed": 18,
            "skipped": {"足なし": 1, "理由B": 2},
            "base_mismatch_rows": [{"symbol": "7203"}, {"symbol": "6758"}, {"symbol": "7203"}],
            "no_future_rows": [
                {"predicted_at": "2026-12-01T06:00:00Z"},
                {"predicted_at": "2026-11-30T06:00:00Z"},
            ],
        },
        "2026-12-01_unified.json": {
            "horizon": 5,
            "loaded": 10,
            "scored": 9,
            "saved": 9,
            "seen": 9,
            "fixed": 8,
            "skipped": {"足なし": 0, "理由C": "多い"},
        },
        "2026-12-01_unified_all.json": {"horizon": 5, "loaded": 12, "skipped": {"理由B": True}},
        "2026-12-02_unified_all.json": {"horizon": 5, "loaded": 30, "skipped": "壊れた形"},
    }
    for name, data in records.items():
        (tmp_path / name).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "notes.json").write_text("{}", encoding="utf-8")
    (tmp_path / "2026-12-03_broken.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "2026-12-03_list.json").write_text("[1, 2]", encoding="utf-8")


_DATES = ["2026-12-01", "2026-12-01", "2026-12-02", "2026-12-02"]
_MODELS = ["unified", "unified_all", "unified", "unified_all"]
_REASON_VALUES = {
    "skipped_足なし": [0, None, 1, None],
    "skipped_理由C": [None, None, None, None],
    "skipped_理由B": [None, None, 2, None],
}


def test_skip_trend_table_is_pinned(tmp_path):
    _fill(tmp_path)

    df = load_accuracy_skip_trend(str(tmp_path))

    expected = pd.DataFrame(
        {
            "date": _DATES,
            "model_name": _MODELS,
            "horizon": [5, 5, 5, 5],
            "loaded": [10, 12, 20, 30],
            "scored": [9, None, 18, None],
            "saved": [9, None, 17, None],
            **_REASON_VALUES,
            "no_future_rows": [None, None, 2, None],
            "oldest_no_future_predicted_at": [None, None, "2026-11-30T06:00:00Z", None],
        }
    )
    int_columns = ["horizon", "loaded", "scored", "saved", *_REASONS, "no_future_rows"]
    expected = expected.astype(dict.fromkeys(int_columns, "Int64"))
    pd.testing.assert_frame_equal(df, expected)


def test_rescore_trend_table_is_pinned(tmp_path):
    _fill(tmp_path)

    df = load_accuracy_rescore_trend(str(tmp_path))

    expected = pd.DataFrame(
        {
            "date": _DATES,
            "model_name": _MODELS,
            "horizon": [5, 5, 5, 5],
            "loaded": [10, 12, 20, 30],
            "seen": [9, None, 19, None],
            "fixed": [8, None, 18, None],
            **_REASON_VALUES,
            "base_mismatch_count": [None, None, 3, None],
            "base_mismatch_symbols": [None, None, "6758,7203", None],
        }
    )
    int_columns = ["horizon", "loaded", "seen", "fixed", *_REASONS, "base_mismatch_count"]
    expected = expected.astype(dict.fromkeys(int_columns, "Int64"))
    pd.testing.assert_frame_equal(df, expected)
