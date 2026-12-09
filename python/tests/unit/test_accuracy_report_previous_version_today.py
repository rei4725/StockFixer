"""版の境より前の予想の今日の採点を、前の版の欄に残すテスト（#2907）。"""

import json
from datetime import date, datetime, timezone
from unittest.mock import patch

import pandas as pd
import pytest

_TODAY_AT = "20261019_223000"
_MID_AT = "20261016_223000"
_OLD_AT = "20261010_223000"
_SYMBOLS = [("jp", "7203"), ("jp", "6758"), ("us", "AAPL")]
_EARLY = datetime(2026, 10, 15, tzinfo=timezone.utc)
_AFTER_TODAY = datetime(2026, 10, 20, tzinfo=timezone.utc)


def _acc_row(model, market, symbol, predicted_at, pred, act, match):
    return {
        "market": market,
        "symbol": symbol,
        "model_name": model,
        "predicted_at": predicted_at,
        "horizon": 1,
        "predicted_price": 100.0 * (1 + pred),
        "actual_price": 100.0 * (1 + act),
        "predicted_ratio": pred,
        "actual_ratio": act,
        "direction_match": match,
    }


def _accuracy_rows() -> pd.DataFrame:
    rows = []
    for model in ("production", "challenger"):
        rows += [
            _acc_row(model, "jp", "7203", _TODAY_AT, 0.02, 0.01, True),
            _acc_row(model, "jp", "6758", _TODAY_AT, 0.01, -0.03, False),
            _acc_row(model, "us", "AAPL", _TODAY_AT, 0.03, 0.02, True),
            _acc_row(model, "jp", "7203", _MID_AT, 0.01, 0.02, True),
            _acc_row(model, "jp", "7203", _OLD_AT, 0.06, -0.01, False),
        ]
    return pd.DataFrame(rows)


def _snapshot(model_version):
    return pd.DataFrame(
        [
            {"market": m, "symbol": s, "predicted_at": _TODAY_AT, "model_version": model_version}
            for m, s in _SYMBOLS
        ]
    )


def _write(tmp_path, trained_at, changed_at):
    from src.prediction.accuracy_report import write_daily_accuracy_report

    with (
        patch("src.prediction.db.load_prediction_accuracy", return_value=_accuracy_rows()),
        patch(
            "src.prediction.db.load_prediction_results",
            side_effect=lambda **kw: _snapshot(kw.get("model_version")),
        ),
        patch(
            "src.prediction.challenger_window.current_challenger_trained_at",
            return_value=trained_at,
        ),
        patch(
            "src.prediction.challenger_window.current_production_changed_at",
            return_value=changed_at,
        ),
    ):
        path = write_daily_accuracy_report(
            report_date=date(2026, 10, 20),
            output_dir=str(tmp_path),
            sector_getter=lambda market, symbol: "Technology",
        )
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _assert_previous_today(section, boundary):
    prev = section["previous_version_today"]
    assert prev["n_scored"] == 3
    assert prev["direction_accuracy"] == pytest.approx(2 / 3)
    assert prev["mean_abs_error"] == pytest.approx((0.01 + 0.04 + 0.01) / 3)
    assert prev["by_market"]["jp"]["n_scored"] == 2
    assert prev["by_market"]["us"]["n_scored"] == 1
    assert prev["top_misses"][0]["symbol"] == "6758"
    assert prev["version_until"] == boundary.isoformat()


def test_production_previous_version_today_is_written_after_swap(tmp_path):
    """入れ替えの翌朝、前の版の production の今日の採点が件数とともに残ること"""
    report = _write(tmp_path, _EARLY, _AFTER_TODAY)
    _assert_previous_today(report["models"]["production"]["1"], _AFTER_TODAY)


def test_challenger_previous_version_today_is_written_after_retrain(tmp_path):
    """学び直しの翌朝、前の版の challenger の今日の採点が件数とともに残ること"""
    report = _write(tmp_path, _AFTER_TODAY, _EARLY)
    _assert_previous_today(report["models"]["challenger"]["1"], _AFTER_TODAY)


def test_current_version_fields_unchanged_when_today_predates_boundary(tmp_path):
    """境より前の回の日も、今の版の今日の欄・four_week・version_since・t は0件のまま変わらないこと"""
    report = _write(tmp_path, _AFTER_TODAY, _AFTER_TODAY)
    for model in ("production", "challenger"):
        section = report["models"][model]["1"]
        assert section["n_scored"] == 0
        assert section["by_market"] == {}
        assert section["top_misses"] == []
        assert section["four_week"]["n_scored"] == 0
        assert section["four_week"]["n_days"] == 0
        assert section["version_since"] == _AFTER_TODAY.isoformat()
        assert section["daily_rank_corr_tstat"]["daily_rank_corr_n_days"] == 0
        assert section["daily_rank_corr_tstat"]["daily_rank_corr_t"] is None
        assert section["previous_version_today"]["n_scored"] == 3


def test_no_previous_version_field_when_today_is_after_boundary(tmp_path):
    """境より後の回の日は、前の版の欄を足さず、今の版の欄は今までどおり数えること"""
    report = _write(tmp_path, _EARLY, _EARLY)
    for model in ("production", "challenger"):
        section = report["models"][model]["1"]
        assert "previous_version_today" not in section
        assert section["n_scored"] == 3
        assert section["four_week"]["n_scored"] == 4
        assert section["four_week"]["n_days"] == 2
        assert section["version_since"] == _EARLY.isoformat()


def test_accuracy_trend_reads_json_with_previous_version_field(tmp_path):
    """採点の JSON を読む表が、前の版の欄のある JSON を読んで落ちないこと"""
    from src.reporting import accuracy_trend

    _write(tmp_path, _AFTER_TODAY, _AFTER_TODAY)
    reports = accuracy_trend.load_accuracy_reports(str(tmp_path))
    assert len(reports) == 1
    accuracy_trend.build_accuracy_trend(reports)
    accuracy_trend.load_four_week_trend(str(tmp_path))
    accuracy_trend.load_rank_corr_t_trend(str(tmp_path))
    accuracy_trend.load_accuracy_trend(str(tmp_path), 5)
