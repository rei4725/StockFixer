"""採点の JSON の production の欄を、production が最後に変わった時刻より後の行に絞るテスト（#2228）。"""

import json
import logging
from datetime import date, datetime, timezone
from unittest.mock import patch

import pandas as pd
import pytest

_TODAY_AT = "20261019_223000"
_MID_AT = "20261016_223000"
_OLD_AT = "20261010_223000"
_SYMBOLS = [("jp", "7203"), ("jp", "6758")]
_CHALLENGER_TRAINED_AT = datetime(2026, 10, 15, tzinfo=timezone.utc)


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
            # 今日の採点
            _acc_row(model, "jp", "7203", _TODAY_AT, 0.02, 0.01, True),
            _acc_row(model, "jp", "6758", _TODAY_AT, 0.01, -0.03, False),
            # 10/15 より後の前の日
            _acc_row(model, "jp", "7203", _MID_AT, 0.01, 0.02, True),
            # 10/15 より前（替わる前の production の予想）
            _acc_row(model, "jp", "7203", _OLD_AT, 0.06, -0.01, False),
            _acc_row(model, "jp", "6758", _OLD_AT, 0.07, -0.01, False),
        ]
    return pd.DataFrame(rows)


def _snapshot(model_version):
    return pd.DataFrame(
        [
            {"market": m, "symbol": s, "predicted_at": _TODAY_AT, "model_version": model_version}
            for m, s in _SYMBOLS
        ]
    )


def _write(tmp_path, production_changed_at):
    from src.prediction.accuracy_report import write_daily_accuracy_report

    with (
        patch("src.prediction.db.load_prediction_accuracy", return_value=_accuracy_rows()),
        patch(
            "src.prediction.db.load_prediction_results",
            side_effect=lambda **kw: _snapshot(kw.get("model_version")),
        ),
        patch(
            "src.prediction.challenger_window.current_challenger_trained_at",
            return_value=_CHALLENGER_TRAINED_AT,
        ),
        patch(
            "src.prediction.challenger_window.current_production_changed_at",
            return_value=production_changed_at,
        ),
    ):
        path = write_daily_accuracy_report(
            report_date=date(2026, 10, 20),
            output_dir=str(tmp_path),
            sector_getter=lambda market, symbol: "Technology",
        )
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _assert_challenger_unchanged(report):
    challenger = report["models"]["challenger"]["1"]
    assert challenger["version_since"] == _CHALLENGER_TRAINED_AT.isoformat()
    assert challenger["n_scored"] == 2
    assert challenger["four_week"]["n_scored"] == 3
    assert challenger["four_week"]["n_days"] == 2


def test_production_four_week_counts_only_rows_after_change(tmp_path):
    """窓の途中で production が替わったら、4週は替わった後の行だけで数えること"""
    changed_at = datetime(2026, 10, 15, tzinfo=timezone.utc)
    report = _write(tmp_path, changed_at)

    prod = report["models"]["production"]["1"]
    assert prod["n_scored"] == 2
    assert prod["four_week"]["n_scored"] == 3
    assert prod["four_week"]["n_days"] == 2
    assert prod["four_week"]["mean_abs_predicted_ratio"] == pytest.approx(0.04 / 3)
    assert prod["version_since"] == changed_at.isoformat()
    _assert_challenger_unchanged(report)


def test_production_today_is_empty_when_scored_predictions_predate_change(tmp_path):
    """今日採点した予想が全部替わる前のものなら、今日の欄は0件で JSON が書けること"""
    changed_at = datetime(2026, 10, 20, tzinfo=timezone.utc)
    report = _write(tmp_path, changed_at)

    prod = report["models"]["production"]["1"]
    assert prod["n_scored"] == 0
    assert prod["top_misses"] == []
    assert prod["by_sector"] == {}
    assert prod["four_week"]["n_scored"] == 0
    assert prod["four_week"]["n_days"] == 0
    assert prod["version_since"] == changed_at.isoformat()
    _assert_challenger_unchanged(report)


def test_production_keeps_28_day_window_when_change_time_unknown(tmp_path):
    """変わった時刻が分からなければ、今までどおり28日の行で数えること"""
    report = _write(tmp_path, None)

    prod = report["models"]["production"]["1"]
    assert prod["version_since"] is None
    assert prod["n_scored"] == 2
    assert prod["four_week"]["n_scored"] == 5
    assert prod["four_week"]["n_days"] == 3
    assert prod["four_week"]["mean_abs_predicted_ratio"] == pytest.approx(0.17 / 5)
    _assert_challenger_unchanged(report)


def test_production_window_logs_version_since_and_dropped_rows(tmp_path, caplog):
    """production の境の時刻と、除いた旧版の行の件数を info に出すこと"""
    changed_at = datetime(2026, 10, 15, tzinfo=timezone.utc)
    with caplog.at_level(logging.INFO):
        _write(tmp_path, changed_at)

    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    hits = [m for m in messages if "production の版の境" in m]
    assert len(hits) == 1
    assert changed_at.isoformat() in hits[0]
    assert "2件 除く" in hits[0]
