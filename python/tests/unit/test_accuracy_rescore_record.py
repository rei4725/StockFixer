"""採点の付け直しで基準の足が合わない行を results/accuracy_rescore に残すテスト（#2869）。"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.prediction.db import load_prediction_accuracy, save_prediction_accuracy
from src.utils.data_path_utils import get_results_dir
from src.utils.db._bulk import bulk_insert
from src.utils.db._connection import _db_connection

_RESCORE = "src.prediction.accuracy_rescore"
_PREDICTED_AT = "20261117_224500"


def _bars(symbol, closes):
    df = pd.DataFrame(
        [
            {
                "market": "us",
                "symbol": symbol,
                "ticker": symbol,
                "timeframe": "1d",
                "ts": pd.Timestamp(day),
                "close": close,
            }
            for day, close in closes.items()
        ]
    )
    with _db_connection() as con:
        bulk_insert(con, "market_data_raw", df, columns=list(df.columns))


def _score(symbol, actual, model="production", base=100.0):
    save_prediction_accuracy(
        [
            {
                "market": "us",
                "symbol": symbol,
                "model_name": model,
                "predicted_at": _PREDICTED_AT,
                "horizon": 1,
                "predicted_price": base * 1.01,
                "actual_price": actual,
                "predicted_ratio": 0.01,
                "actual_ratio": (actual - base) / base,
                "direction_match": actual >= base,
            }
        ]
    )


def _rescore(model="production"):
    from src.prediction.accuracy_rescore import rescore_fixed_bars

    return rescore_fixed_bars(model_name=model)


def _records():
    record_dir = Path(get_results_dir()) / "accuracy_rescore"
    return sorted(record_dir.glob("*.json")) if record_dir.is_dir() else []


def _read_only_record():
    paths = _records()
    assert len(paths) == 1
    return json.loads(paths[0].read_text(encoding="utf-8"))


def test_mismatch_rows_are_recorded_with_counts():
    """基準の足が合わない行の一覧と、理由ごとの件数が JSON に書かれること"""
    _bars("OKA", {"2026-11-17": 100.0, "2026-11-18": 98.0})
    _score("OKA", 101.0)  # 付け直す行
    _bars("BAD", {"2026-11-17": 90.0, "2026-11-18": 98.0})
    _score("BAD", 98.0)  # 基準の足 90 と現在値 100 が合わない
    _score("NOBAR", 101.0)  # 足なし

    assert _rescore() == 1

    data = _read_only_record()
    assert data["model_name"] == "production"
    assert data["horizon"] == 1
    assert data["loaded"] == 3
    assert data["seen"] == 3
    assert data["fixed"] == 1
    assert data["skipped"] == {"足なし": 1, "基準の足が合わない": 1, "記録待ちの分割の段差": 0}
    assert len(data["base_mismatch_rows"]) == 1
    row = data["base_mismatch_rows"][0]
    assert row["market"] == "us"
    assert row["symbol"] == "BAD"
    assert row["model_name"] == "production"
    assert row["predicted_at"] == _PREDICTED_AT
    assert abs(row["current_price"] - 100.0) < 1e-9
    assert row["base_bar_date"] == "2026-11-17"
    assert row["base_close"] == 90.0


def test_no_mismatch_writes_empty_list():
    """食い違いの無い日も、空の一覧で書くこと"""
    _bars("OKB", {"2026-11-17": 100.0, "2026-11-18": 98.0})
    _score("OKB", 101.0)

    assert _rescore() == 1

    data = _read_only_record()
    assert data["base_mismatch_rows"] == []
    assert data["skipped"]["基準の足が合わない"] == 0


def test_no_rows_writes_empty_record():
    """採点の行が無い回も、0件の記録を書くこと"""
    assert _rescore() == 0
    data = _read_only_record()
    assert data["loaded"] == 0
    assert data["base_mismatch_rows"] == []


def test_record_failure_does_not_break_rescore():
    """記録を書けなくても、付け直しは今までどおり保存して数を返すこと"""
    _bars("OKC", {"2026-11-17": 100.0, "2026-11-18": 98.0})
    _score("OKC", 101.0)

    with patch(
        "src.prediction.accuracy_rescore_record.write_json_atomic",
        side_effect=OSError("disk full"),
    ):
        assert _rescore() == 1

    assert _records() == []
    df = load_prediction_accuracy(symbol="OKC", horizon=1, model_name="production", limit=0)
    assert df.iloc[0]["actual_price"] == 98.0


def test_writer_names_file_by_jst_date_and_model(tmp_path):
    """名前は JST の日付と model_name で、同じ日のやり直しは上書きすること"""
    from src.prediction.accuracy_rescore_record import write_accuracy_rescore_record

    # 2026-12-08 16:00 UTC = 2026-12-09 01:00 JST
    now = datetime(2026, 12, 8, 16, 0, tzinfo=timezone.utc)
    kwargs = {
        "horizon": 1,
        "loaded": 2,
        "seen": 2,
        "fixed": 0,
        "skipped": {"基準の足が合わない": 1},
        "base_mismatch_rows": [],
        "out_dir": str(tmp_path),
        "now": now,
    }
    first = write_accuracy_rescore_record("challenger", **kwargs)
    second = write_accuracy_rescore_record("challenger", **(kwargs | {"fixed": 1}))

    assert first == second == os.path.join(str(tmp_path), "2026-12-09_challenger.json")
    data = json.loads(Path(second).read_text(encoding="utf-8"))
    assert data["date"] == "2026-12-09"
    assert data["fixed"] == 1
