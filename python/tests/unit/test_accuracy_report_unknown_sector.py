"""採点の JSON の unknown_sector_symbols（業種を引けなかった銘柄の一覧、#2596）のテスト。"""

import json
from datetime import date

import pandas as pd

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
    return pd.DataFrame(
        [
            _row("us", "MSFT", 0.01, 0.02, True),
            _row("jp", "7203", 0.02, 0.01, True),
            _row("us", "BAD", -0.01, 0.01, False),
            _row("jp", "9999", 0.01, -0.01, False),
            _row("us", "AAPL", 0.01, 0.01, True),
        ]
    )


def _getter(calls):
    def getter(market, symbol):
        calls.append((market, symbol))
        if symbol == "BAD":
            raise RuntimeError("yfinance down")
        if symbol == "9999":
            return ""
        return {"MSFT": "Technology", "AAPL": "Technology", "7203": "Consumer Cyclical"}[symbol]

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


def test_unknown_sector_symbols_lists_failed_and_empty_only(tmp_path):
    calls: list = []
    section = _read(_report(tmp_path).write(_getter(calls)))

    assert section["unknown_sector_symbols"] == [
        {"market": "jp", "symbol": "9999"},
        {"market": "us", "symbol": "BAD"},
    ]
    # 業種は銘柄ごとに1回だけ引く
    assert sorted(calls) == sorted(set(calls))
    assert len(calls) == 5


def test_by_sector_unchanged(tmp_path):
    report = _report(tmp_path)
    section = _read(report.write(_getter([])))

    assert set(section["by_sector"]) == {"Technology", "Consumer Cyclical", "UNKNOWN"}
    assert section["by_sector"]["UNKNOWN"]["n_scored"] == 2
    assert section["by_sector"]["Technology"]["n_scored"] == 2
    expected = build_horizon_report(_today(), _today(), _getter([]))
    for key in ("by_sector", "by_market", "by_magnitude", "four_week"):
        assert section[key] == json.loads(json.dumps(expected[key])), key


def test_no_unknown_gives_empty_list(tmp_path):
    report = _report(tmp_path)
    section = _read(report.write(lambda market, symbol: "Tech"))
    assert section["unknown_sector_symbols"] == []


def test_no_sector_getter_adds_no_field(tmp_path):
    section = _read(_report(tmp_path).write(None))
    assert "unknown_sector_symbols" not in section
    assert section["by_sector"] == {}
