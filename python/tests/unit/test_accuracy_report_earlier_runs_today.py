"""スナップショットの前の回の採点済みの行を、今日の欄とは別の欄に残すテスト（#3145）。"""

import json
from datetime import date, datetime, timezone
from unittest.mock import patch

import pandas as pd
import pytest

_TODAY_AT = "20261019_223000"
_EARLIER_AT = "20261016_223000"
_LATEST = [("jp", "7203"), ("jp", "6758"), ("us", "AAPL")]
_EARLY = datetime(2026, 10, 15, tzinfo=timezone.utc)
# 前の回（10-16）と今の回（10-19）の間の境
_BETWEEN = datetime(2026, 10, 18, tzinfo=timezone.utc)


def _acc_row(model, market, symbol, predicted_at, pred, act, match):
    return {
        "market": market,
        "symbol": symbol,
        "model_name": model,
        "predicted_at": predicted_at,
        "horizon": 1,
        "predicted_price": 100.0 * (1 + pred),
        "actual_price": None if act is None else 100.0 * (1 + act),
        "predicted_ratio": pred,
        "actual_ratio": act,
        "direction_match": match,
    }


def _accuracy_rows(earlier_scored: bool) -> pd.DataFrame:
    rows = []
    for model in ("production", "challenger"):
        rows += [
            _acc_row(model, "jp", "7203", _TODAY_AT, 0.02, 0.01, True),
            _acc_row(model, "jp", "6758", _TODAY_AT, 0.01, -0.03, False),
            _acc_row(model, "us", "AAPL", _TODAY_AT, 0.03, 0.02, True),
        ]
        if earlier_scored:
            rows += [
                _acc_row(model, "us", "LKQ", _EARLIER_AT, 0.02, 0.01, True),
                _acc_row(model, "us", "LMT", _EARLIER_AT, 0.01, -0.02, False),
                _acc_row(model, "jp", "1570", _EARLIER_AT, -0.01, -0.02, True),
            ]
        else:
            rows += [
                _acc_row(model, "us", "LKQ", _EARLIER_AT, 0.02, None, None),
                _acc_row(model, "us", "LMT", _EARLIER_AT, 0.01, None, None),
            ]
    return pd.DataFrame(rows)


def _snapshot(model_version, with_earlier):
    keys = [(m, s, _TODAY_AT) for m, s in _LATEST]
    if with_earlier:
        keys += [("us", "LKQ", _EARLIER_AT), ("us", "LMT", _EARLIER_AT)]
        keys += [("jp", "1570", _EARLIER_AT)]
    return pd.DataFrame(
        [
            {"market": m, "symbol": s, "predicted_at": at, "model_version": model_version}
            for m, s, at in keys
        ]
    )


def _write(tmp_path, *, with_earlier=True, earlier_scored=True, boundary=_EARLY):
    from src.prediction.accuracy_report import write_daily_accuracy_report

    with (
        patch(
            "src.prediction.db.load_prediction_accuracy",
            return_value=_accuracy_rows(earlier_scored),
        ),
        patch(
            "src.prediction.db.load_prediction_results",
            side_effect=lambda **kw: _snapshot(kw.get("model_version"), with_earlier),
        ),
        patch(
            "src.prediction.challenger_window.current_challenger_trained_at",
            return_value=boundary,
        ),
        patch(
            "src.prediction.challenger_window.current_production_changed_at",
            return_value=boundary,
        ),
    ):
        path = write_daily_accuracy_report(
            report_date=date(2026, 10, 20),
            output_dir=str(tmp_path),
            sector_getter=lambda market, symbol: "Technology",
        )
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def test_earlier_run_scored_rows_written_and_today_unchanged(tmp_path):
    """前の回の採点済みの行が件数と銘柄つきで残り、今日の欄の件数は変わらないこと"""
    report = _write(tmp_path)
    for model in ("production", "challenger"):
        section = report["models"][model]["1"]
        assert section["n_scored"] == 3
        assert section["by_market"]["jp"]["n_scored"] == 2
        assert section["by_market"]["us"]["n_scored"] == 1
        assert section["four_week"]["n_scored"] == 6
        earlier = section["earlier_runs_today"]
        assert earlier["n_scored"] == 3
        assert earlier["direction_accuracy"] == pytest.approx(2 / 3)
        assert earlier["mean_abs_error"] == pytest.approx((0.01 + 0.03 + 0.01) / 3)
        assert earlier["by_market"]["us"]["n_scored"] == 2
        assert earlier["by_market"]["jp"]["n_scored"] == 1
        assert earlier["rows"] == [
            {"market": "jp", "symbol": "1570", "predicted_at": _EARLIER_AT},
            {"market": "us", "symbol": "LKQ", "predicted_at": _EARLIER_AT},
            {"market": "us", "symbol": "LMT", "predicted_at": _EARLIER_AT},
        ]


def test_no_field_when_snapshot_has_only_latest_run(tmp_path):
    """前の回の行がスナップショットに無い日は欄を足さないこと"""
    report = _write(tmp_path, with_earlier=False)
    for model in ("production", "challenger"):
        section = report["models"][model]["1"]
        assert "earlier_runs_today" not in section
        assert section["n_scored"] == 3


def test_no_field_when_earlier_rows_are_not_scored(tmp_path):
    """前の回の行がまだデータなし（採点なし）だけの日は欄を足さないこと"""
    report = _write(tmp_path, earlier_scored=False)
    for model in ("production", "challenger"):
        section = report["models"][model]["1"]
        assert "earlier_runs_today" not in section
        assert section["n_scored"] == 3
        assert section["four_week"]["n_scored"] == 3


def test_earlier_rows_before_version_boundary_are_excluded(tmp_path):
    """版の境より前の前の回の行は earlier_runs_today に入らないこと"""
    report = _write(tmp_path, boundary=_BETWEEN)
    for model in ("production", "challenger"):
        section = report["models"][model]["1"]
        assert "earlier_runs_today" not in section
        assert "previous_version_today" not in section
        assert section["n_scored"] == 3
        assert section["four_week"]["n_scored"] == 3


def test_accuracy_trend_reads_json_with_earlier_runs_field(tmp_path):
    """採点の JSON を読む表が、前の回の欄のある JSON を読んで落ちないこと"""
    from src.reporting import accuracy_trend

    _write(tmp_path)
    reports = accuracy_trend.load_accuracy_reports(str(tmp_path))
    assert len(reports) == 1
    accuracy_trend.build_accuracy_trend(reports)
    accuracy_trend.load_four_week_trend(str(tmp_path))
    accuracy_trend.load_rank_corr_t_trend(str(tmp_path))
    accuracy_trend.load_accuracy_trend(str(tmp_path), 5)
