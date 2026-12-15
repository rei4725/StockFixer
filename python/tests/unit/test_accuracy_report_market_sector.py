"""採点の JSON の by_market_sector（市場ごとの業種の内訳、#3322）のテスト。"""

import json
from datetime import date

import pandas as pd
import pytest

from src.prediction.accuracy_report import DailyAccuracyReport, build_horizon_report

_AT = "20261019_223000"


def _row(market, symbol, pred, act, match):
    return {
        "market": market,
        "symbol": symbol,
        "model_name": "production",
        "predicted_at": _AT,
        "horizon": 1,
        "predicted_ratio": pred,
        "actual_ratio": act,
        "direction_match": match,
    }


def _today() -> pd.DataFrame:
    # jp は4件中1件、us は5件中5件の的中。Materials と Tech に両方の市場がある
    return pd.DataFrame(
        [
            _row("jp", "5401", 0.01, -0.02, False),
            _row("jp", "5411", 0.01, -0.01, False),
            _row("jp", "6758", 0.02, 0.01, True),
            _row("jp", "6501", 0.01, -0.03, False),
            _row("us", "DOW", 0.01, 0.02, True),
            _row("us", "AAPL", 0.01, 0.01, True),
            _row("us", "MSFT", -0.01, -0.02, True),
            _row("us", "NVDA", 0.02, 0.03, True),
            _row("us", "BAD", -0.01, -0.01, True),
        ]
    )


_SECTORS = {
    "5401": "Materials",
    "5411": "Materials",
    "DOW": "Materials",
    "6758": "Tech",
    "6501": "Tech",
    "AAPL": "Tech",
    "MSFT": "Tech",
    "NVDA": "Tech",
}


def _getter(calls):
    def getter(market, symbol):
        calls.append((market, symbol))
        if symbol == "BAD":
            raise RuntimeError("yfinance down")
        return _SECTORS[symbol]

    return getter


def _report(tmp_path) -> DailyAccuracyReport:
    today = _today()
    section = build_horizon_report(today, today, None)
    return DailyAccuracyReport(
        report_date=date(2026, 10, 20),
        output_dir=str(tmp_path),
        sections={"production": {"1": section}},
        today_rows={("production", "1"): today},
    )


def _read(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)["models"]["production"]["1"]


def test_by_market_sector_counts_match_hand_counts(tmp_path):
    section = _read(_report(tmp_path).write(_getter([])))
    by_ms = section["by_market_sector"]

    assert set(by_ms) == {"jp", "us"}
    assert set(by_ms["jp"]) == {"Materials", "Tech"}
    assert set(by_ms["us"]) == {"Materials", "Tech", "UNKNOWN"}
    assert by_ms["jp"]["Materials"]["n_scored"] == 2
    assert by_ms["jp"]["Materials"]["direction_accuracy"] == pytest.approx(0.0)
    assert by_ms["jp"]["Tech"]["n_scored"] == 2
    assert by_ms["jp"]["Tech"]["direction_accuracy"] == pytest.approx(0.5)
    assert by_ms["us"]["Materials"]["n_scored"] == 1
    assert by_ms["us"]["Materials"]["direction_accuracy"] == pytest.approx(1.0)
    assert by_ms["us"]["Tech"]["n_scored"] == 3
    assert by_ms["us"]["Tech"]["direction_accuracy"] == pytest.approx(1.0)
    assert by_ms["us"]["UNKNOWN"]["n_scored"] == 1
    # 混ぜた業種の的中は市場の割合で決まる（Materials は 1/3、Tech は 4/5）
    assert section["by_sector"]["Materials"]["direction_accuracy"] == pytest.approx(1 / 3)
    assert section["by_sector"]["Tech"]["direction_accuracy"] == pytest.approx(0.8)


def test_by_market_sector_sums_to_by_sector(tmp_path):
    section = _read(_report(tmp_path).write(_getter([])))
    for sector, summary in section["by_sector"].items():
        total = sum(
            sectors[sector]["n_scored"]
            for sectors in section["by_market_sector"].values()
            if sector in sectors
        )
        assert total == summary["n_scored"], sector


def test_sector_looked_up_once_per_symbol(tmp_path):
    calls: list = []
    _report(tmp_path).write(_getter(calls))
    assert sorted(calls) == sorted(set(calls))
    assert len(calls) == 9


def test_existing_fields_unchanged(tmp_path):
    section = _read(_report(tmp_path).write(_getter([])))
    expected = build_horizon_report(_today(), _today(), _getter([]))
    for key in ("by_sector", "by_market", "by_magnitude", "four_week"):
        assert section[key] == json.loads(json.dumps(expected[key])), key
    assert section["unknown_sector_symbols"] == [{"market": "us", "symbol": "BAD"}]


def test_no_sector_getter_adds_no_by_market_sector(tmp_path):
    section = _read(_report(tmp_path).write(None))
    assert "by_market_sector" not in section
    assert section["by_sector"] == {}


def test_build_horizon_report_has_no_by_market_sector():
    today = _today()
    assert "by_market_sector" not in build_horizon_report(today, today, None)
    assert "by_market_sector" not in build_horizon_report(today, today, _getter([]))
