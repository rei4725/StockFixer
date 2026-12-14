"""accuracy_report_summary の集計の部品を直に呼んで枝を確かめる（#3267）。"""

from __future__ import annotations

import math

import pandas as pd

from src.prediction.accuracy_report_summary import (
    _ACCURACY_COLUMNS,
    _breakdown,
    _row_base_day,
    _summary,
    _top_misses,
    _with_abs_error,
)


def _miss_rows(errors: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "market": ["us"] * len(errors),
            "symbol": [f"S{i}" for i in range(len(errors))],
            "predicted_at": ["20261210_000000"] * len(errors),
            "predicted_ratio": [0.01] * len(errors),
            "actual_ratio": [0.02] * len(errors),
            "abs_error": errors,
        }
    )


class TestRowBaseDay:
    def test_unreadable_timestamp_returns_first_eight_chars(self) -> None:
        assert _row_base_day("garbage_x", "jp") == "garbage_"

    def test_unknown_market_returns_utc_date(self) -> None:
        # 16:00 UTC は jp なら翌日の 01:00 JST だが、市場が不明なら UTC の日付のまま
        assert _row_base_day("20261210_160000", "xx") == "20261210"

    def test_jp_before_close_returns_previous_day(self) -> None:
        # 00:00 UTC = 09:00 JST、引け 15:30 より前なので前の日
        assert _row_base_day("20261210_000000", "jp") == "20261209"

    def test_jp_after_close_returns_same_day(self) -> None:
        # 07:00 UTC = 16:00 JST、引けの後なのでその日
        assert _row_base_day("20261210_070000", "jp") == "20261210"


class TestTopMisses:
    def test_drops_nan_and_sorts_descending(self) -> None:
        rows = _miss_rows([0.1, float("nan"), 0.3, 0.2])
        result = _top_misses(rows, top_n=10)
        assert [r["symbol"] for r in result] == ["S2", "S3", "S0"]
        assert [r["abs_error"] for r in result] == [0.3, 0.2, 0.1]

    def test_ties_keep_row_order(self) -> None:
        rows = _miss_rows([0.2, 0.5, 0.2, 0.2])
        result = _top_misses(rows, top_n=10)
        assert [r["symbol"] for r in result] == ["S1", "S0", "S2", "S3"]

    def test_top_n_cuts(self) -> None:
        rows = _miss_rows([0.1, 0.4, 0.3, 0.2])
        result = _top_misses(rows, top_n=2)
        assert [r["symbol"] for r in result] == ["S1", "S2"]

    def test_row_fields(self) -> None:
        result = _top_misses(_miss_rows([0.1]), top_n=1)
        assert result == [
            {
                "market": "us",
                "symbol": "S0",
                "predicted_at": "20261210_000000",
                "predicted_ratio": 0.01,
                "actual_ratio": 0.02,
                "abs_error": 0.1,
            }
        ]

    def test_all_nan_returns_empty_list(self) -> None:
        rows = _miss_rows([float("nan"), float("nan")])
        assert _top_misses(rows, top_n=5) == []


class TestSummary:
    def test_all_missing_gives_none(self) -> None:
        rows = pd.DataFrame(
            {
                "predicted_ratio": [0.01, -0.02],
                "actual_ratio": [0.02, 0.01],
                "direction_match": [None, None],
                "abs_error": [float("nan"), float("nan")],
            }
        )
        summary = _summary(rows)
        assert summary["n_scored"] == 2
        assert summary["direction_accuracy"] is None
        assert summary["mean_abs_error"] is None

    def test_values_when_present(self) -> None:
        rows = pd.DataFrame(
            {
                "predicted_ratio": [0.01, -0.02],
                "actual_ratio": [0.02, 0.01],
                "direction_match": [True, False],
                "abs_error": [0.01, 0.03],
            }
        )
        summary = _summary(rows)
        assert summary["n_scored"] == 2
        assert summary["direction_accuracy"] == 0.5
        assert math.isclose(summary["mean_abs_error"], 0.02)


class TestWithAbsError:
    def test_none_returns_empty_frame_with_columns(self) -> None:
        result = _with_abs_error(None)  # type: ignore[arg-type]
        assert len(result) == 0
        assert list(result.columns) == _ACCURACY_COLUMNS + ["date", "abs_error"]

    def test_empty_frame_returns_empty_frame_with_columns(self) -> None:
        result = _with_abs_error(pd.DataFrame())
        assert len(result) == 0
        assert list(result.columns) == _ACCURACY_COLUMNS + ["date", "abs_error"]


class TestBreakdown:
    def test_empty_rows_return_empty_dict(self) -> None:
        rows = pd.DataFrame(columns=_ACCURACY_COLUMNS + ["abs_error"])
        assert _breakdown(rows, pd.Series([], dtype=object)) == {}
