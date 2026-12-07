"""まだデータなしで飛ばした行の一覧を採点の記録に残す（#2786）のテスト。"""

import json
from datetime import datetime, timezone
from unittest.mock import patch

import pandas as pd

from src.prediction.accuracy_skip_record import write_accuracy_skip_record
from src.reporting.accuracy_skip_trend import (
    BASE_COLUMNS,
    NO_FUTURE_COLUMNS,
    load_accuracy_skip_trend,
)

_NOW = datetime(2026, 12, 2, 3, 0, tzinfo=timezone.utc)


def _pred(n: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "market": ["jp"] * n,
            "symbol": [f"S{i}" for i in range(n)],
            "predicted_at": ["20261016_013000"] * n,
            "avg_pred_price": [1050.0] * n,
            "current_price": [1000.0] * n,
        }
    )


@patch("src.prediction.accuracy_skip_record.write_accuracy_skip_record")
@patch("src.prediction.db.load_drift_summary")
@patch("src.prediction.db.save_prediction_accuracy")
@patch("src.utils.db.load_raw_ohlcv")
@patch("src.prediction.db.load_prediction_results")
def test_all_no_future_rows_are_passed_to_record(
    mock_load, mock_ohlcv, mock_save, mock_drift, mock_write
):
    from src.prediction.prediction_pipeline import run_accuracy_check

    n = 8
    mock_load.return_value = _pred(n)
    mock_ohlcv.return_value = pd.DataFrame(
        {"Close": [1000.0, 1010.0]},
        index=pd.DatetimeIndex(pd.to_datetime(["2026-10-14", "2026-10-15"]), name="Date"),
    )
    mock_drift.return_value = pd.DataFrame({"x": [1]})

    result = run_accuracy_check(horizon=1)

    pd.testing.assert_frame_equal(result, pd.DataFrame({"x": [1]}))
    mock_save.assert_not_called()
    args, kwargs = mock_write.call_args
    assert args[5]["まだデータなし"] == n
    rows = kwargs["no_future_rows"]
    assert len(rows) == n
    assert [(r["market"], r["symbol"]) for r in rows] == [("jp", f"S{i}") for i in range(n)]
    assert all(r["predicted_at"] == "20261016_013000" for r in rows)
    assert all(r["last_bar_date"] == "2026-10-15" for r in rows)


def test_record_writes_list_only_when_given(tmp_path):
    rows = [
        {
            "market": "us",
            "symbol": "KVUE",
            "predicted_at": "20261101_224523",
            "last_bar_date": "2026-10-30",
        }
    ]
    old = write_accuracy_skip_record(
        "production", 5, 3, 2, 2, {"まだデータなし": 1}, str(tmp_path), _NOW
    )
    data = json.loads(open(old, encoding="utf-8").read())
    assert "no_future_rows" not in data

    new = write_accuracy_skip_record(
        "challenger", 5, 3, 2, 2, {"まだデータなし": 1}, str(tmp_path), _NOW, no_future_rows=rows
    )
    data = json.loads(open(new, encoding="utf-8").read())
    assert data["no_future_rows"] == rows


def test_trend_columns_null_for_old_records_and_base_unchanged(tmp_path):
    write_accuracy_skip_record(
        "production",
        5,
        10,
        8,
        8,
        {"まだデータなし": 2},
        str(tmp_path),
        datetime(2026, 12, 1, 3, 0, tzinfo=timezone.utc),
    )
    before = load_accuracy_skip_trend(str(tmp_path))
    rows = [
        {
            "market": "us",
            "symbol": "TECH",
            "predicted_at": "20261202_225727",
            "last_bar_date": "2026-12-02",
        },
        {
            "market": "us",
            "symbol": "KVUE",
            "predicted_at": "20261101_224523",
            "last_bar_date": "2026-10-30",
        },
    ]
    write_accuracy_skip_record(
        "production", 5, 10, 8, 8, {"まだデータなし": 2}, str(tmp_path), _NOW, no_future_rows=rows
    )

    df = load_accuracy_skip_trend(str(tmp_path))

    assert list(before.columns) == BASE_COLUMNS + ["skipped_まだデータなし"]
    assert list(df.columns) == list(before.columns) + NO_FUTURE_COLUMNS
    pd.testing.assert_frame_equal(df.iloc[:1][before.columns], before)
    count_col, oldest_col = NO_FUTURE_COLUMNS
    assert df[count_col].tolist()[0] is pd.NA and df[count_col].tolist()[1] == 2
    assert df[oldest_col].tolist()[0] is None or pd.isna(df[oldest_col].tolist()[0])
    assert df[oldest_col].tolist()[1] == "20261101_224523"
