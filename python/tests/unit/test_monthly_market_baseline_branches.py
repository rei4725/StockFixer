"""ユニットテスト: 月報の市場別の的中率の部品の枝（#3481）

_after・_window_rows・_challenger_window_rows・_market_rows・_market_row を直に呼び、
列の欠け・読めない時刻・境と同じ時刻・件数0・基準の欠けの枝を確かめる。
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd

from src.reporting.monthly_market_baseline import (
    _after,
    _challenger_window_rows,
    _market_row,
    _market_rows,
    _window_rows,
    market_baseline_lines,
)


def _stamp(dt: datetime) -> str:
    return dt.strftime("%Y%m%d_%H%M%S")


def _recent(days_ago: int = 2) -> datetime:
    return (datetime.now(timezone.utc) - timedelta(days=days_ago)).replace(microsecond=0)


class TestAfter:
    def test_no_predicted_at_column_returns_empty(self):
        df = pd.DataFrame({"market": ["jp", "us"], "model_name": ["challenger"] * 2})
        out = _after(df, datetime(2026, 1, 1, tzinfo=timezone.utc))
        assert out.empty
        assert list(out.columns) == ["market", "model_name"]

    def test_unreadable_time_is_dropped(self):
        since = datetime(2026, 1, 1, tzinfo=timezone.utc)
        df = pd.DataFrame(
            {"predicted_at": ["bad", "20260102_000000"], "market": ["jp", "us"]},
        )
        out = _after(df, since)
        assert out["market"].tolist() == ["us"]

    def test_row_at_since_is_dropped(self):
        since = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
        df = pd.DataFrame(
            {
                "predicted_at": ["20260101_120000", "20260101_120001", "20260101_115959"],
                "market": ["same", "after", "before"],
            }
        )
        out = _after(df, since)
        assert out["market"].tolist() == ["after"]


class TestWindowRows:
    def test_no_model_name_keeps_all_rows_in_window(self):
        df = pd.DataFrame(
            {
                "market": ["jp", "us", "jp"],
                "predicted_at": [
                    _stamp(_recent(2)),
                    _stamp(_recent(3)),
                    _stamp(_recent(60)),
                ],
            }
        )
        out = _window_rows(df, 30)
        assert out.index.tolist() == [0, 1]

    def test_challenger_no_model_name_returns_empty(self):
        df = pd.DataFrame(
            {"market": ["jp", "us"], "predicted_at": [_stamp(_recent(2))] * 2},
        )
        out = _challenger_window_rows(df, 30)
        assert out.empty
        out_since = _challenger_window_rows(df, 30, _recent(10))
        assert out_since.empty


def _metrics(**overrides: object) -> dict:
    base: dict = {
        "n_baseline": 4,
        "majority_baseline_accuracy": 0.5,
        "hit_rate_minus_majority": 0.25,
        "rank_corr": 0.2,
        "predicted_up_rate": 0.75,
    }
    base.update(overrides)
    return base


class TestMarketRows:
    def test_zero_or_missing_n_baseline_market_is_skipped(self):
        df = pd.DataFrame({"market": ["jp", "us", "eu"]})

        def fn(group: pd.DataFrame) -> dict:
            market = group["market"].iloc[0]
            if market == "jp":
                return _metrics(n_baseline=0)
            if market == "eu":
                return {}
            return _metrics()

        rows = _market_rows(df, fn)
        assert rows == ["| us | 4 | 75.00% | 50.00% | +25.00pt | 0.20 | 75.00% |"]

    def test_all_zero_shows_no_data(self):
        df = pd.DataFrame(
            {
                "market": ["jp", "us"],
                "model_name": ["production"] * 2,
                "predicted_at": [_stamp(_recent(2))] * 2,
            }
        )

        def fn(_group: pd.DataFrame) -> dict:
            return _metrics(n_baseline=0)

        assert _market_rows(df, fn) == []
        lines = market_baseline_lines(df, fn)
        assert lines == ["## 市場別の的中率と基準（直近30日）", "", "採点データなし", ""]


class TestMarketRow:
    def test_missing_majority_gives_na_hit(self):
        row = _market_row("jp", _metrics(majority_baseline_accuracy=None))
        assert row == "| jp | 4 | N/A | N/A | +25.00pt | 0.20 | 75.00% |"

    def test_missing_diff_gives_na_hit(self):
        row = _market_row("us", _metrics(hit_rate_minus_majority=None))
        assert row == "| us | 4 | N/A | 50.00% | N/A | 0.20 | 75.00% |"
