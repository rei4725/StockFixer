"""日次の取得の記録の流れの表（#2515）のテスト。"""

import json
import sys
from datetime import datetime
from types import SimpleNamespace

import pandas as pd

from src.domain.types import BatchFailure, BatchResult, MacroStaleSkip, StaleBarLag
from src.orchestration.jobs.fetch_record import build_fetch_record, write_fetch_record
from src.reporting.data_fetch_trend import (
    BASE_COLUMNS,
    MARKET_FIELDS,
    format_data_fetch_csv,
    format_data_fetch_markdown,
    load_data_fetch_trend,
    market_columns,
)

_STEP = SimpleNamespace(issues=[SimpleNamespace(check="price_step")])


def _ok(market: str, symbol: str) -> dict:
    return {"market": market, "symbol": symbol, "status": "success"}


def _skip(market: str, symbol: str, quality=None) -> dict:
    return {"market": market, "symbol": symbol, "status": "skip", "quality_result": quality}


def _write_two_days(tmp_path) -> None:
    # 12-02: 段差・相場の指標・エラー・足の欠けがある日。12-01: すべて成功の日。書く側の関数で形を作る
    busy = BatchResult(
        succeeded=[_ok("jp", "7203"), _ok("us", "AAPL")],
        failed=[BatchFailure(market="us", symbol="MSFT", error="タイムアウト")],
        skipped=[_skip("jp", "8306", _STEP), _skip("us", "NVDA"), _skip("jp", "4063")],
        macro_stale=[MacroStaleSkip(market="us", symbol="NVDA", columns={"vix": "2026-12-01"})],
        stale_bar_lags=[StaleBarLag(market="jp", symbol="7203", last_bar="2026-12-01", days=1)],
    )
    write_fetch_record(
        build_fetch_record(6, busy, {"jp": 3, "us": 3}),
        out_dir=str(tmp_path),
        now=datetime(2026, 12, 2, 6, 0),
    )
    calm = BatchResult(succeeded=[_ok("jp", "7203"), _ok("jp", "8306"), _ok("us", "AAPL")])
    write_fetch_record(
        build_fetch_record(3, calm, {"jp": 2, "us": 1}),
        out_dir=str(tmp_path),
        now=datetime(2026, 12, 1, 6, 0),
    )


def test_two_days_in_date_order_with_counts_from_json(tmp_path):
    _write_two_days(tmp_path)
    df = load_data_fetch_trend(str(tmp_path))

    assert list(df["date"]) == ["2026-12-01", "2026-12-02"]
    assert list(df.columns) == BASE_COLUMNS + market_columns(["jp", "us"])
    for _, row in df.iterrows():
        data = json.loads((tmp_path / f"{row['date']}.json").read_text(encoding="utf-8"))
        assert row["total"] == data["total"]
        assert row["failed_symbol_count"] == len(data["failed_symbols"])
        for entry in data["markets"]:
            for name in MARKET_FIELDS:
                assert row[f"{name}_{entry['market']}"] == entry[name], (row["date"], name)
    busy = df.iloc[1]
    assert busy["skipped_price_step_jp"] == 1 and busy["skipped_other_jp"] == 1
    assert busy["skipped_macro_us"] == 1 and busy["failed_us"] == 1
    assert busy["stale_bar_lags_jp"] == 1 and busy["failed_symbol_count"] == 1
    assert df.iloc[0]["skipped_jp"] == 0 and df.iloc[0]["failed_symbol_count"] == 0


def test_missing_fields_are_null_not_zero(tmp_path):
    old = {"date": "2026-11-30", "total": 4, "markets": [{"market": "jp", "succeeded": 2}]}
    (tmp_path / "2026-11-30.json").write_text(json.dumps(old), encoding="utf-8")
    (tmp_path / "2026-11-29.json").write_text(json.dumps({"date": "2026-11-29"}), encoding="utf-8")

    df = load_data_fetch_trend(str(tmp_path))

    assert list(df["date"]) == ["2026-11-29", "2026-11-30"]
    no_markets, partial = df.iloc[0], df.iloc[1]
    for column in BASE_COLUMNS[1:] + market_columns(["jp", "us"]):
        assert pd.isna(no_markets[column]), column
    assert partial["total"] == 4 and partial["succeeded_jp"] == 2
    assert pd.isna(partial["failed_symbol_count"])
    assert pd.isna(partial["skipped_jp"]) and pd.isna(partial["failed_jp"])
    assert all(pd.isna(partial[c]) for c in market_columns(["us"]))
    csv_last = format_data_fetch_csv(df).splitlines()[2]
    assert csv_last.startswith("2026-11-30,4,null,null,2,null,")
    assert "| 2026-11-30 | 4 | null | null | 2 |" in format_data_fetch_markdown(df)


def test_skips_bad_files_and_adds_extra_market(tmp_path):
    _write_two_days(tmp_path)
    (tmp_path / "2026-11-28.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "2026-11-27.json").write_text("[1, 2]", encoding="utf-8")
    (tmp_path / "latest.json").write_text(json.dumps({"total": 1}), encoding="utf-8")
    extra = {"total": 1, "failed_symbols": [], "markets": [{"market": "hk", "total": 1}]}
    (tmp_path / "2026-12-03.json").write_text(json.dumps(extra), encoding="utf-8")

    df = load_data_fetch_trend(str(tmp_path))

    assert list(df["date"]) == ["2026-12-01", "2026-12-02", "2026-12-03"]
    assert list(df.columns)[-len(MARKET_FIELDS) :] == market_columns(["hk"])
    assert df.iloc[2]["total_hk"] == 1 and pd.isna(df.iloc[2]["total_jp"])
    assert pd.isna(df.iloc[0]["total_hk"])


def test_cli_tail_and_csv(tmp_path, monkeypatch, capsys):
    import run_data_fetch_trend as cli

    _write_two_days(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_data_fetch_trend.py", "--dir", str(tmp_path)])
    cli.main()
    text = capsys.readouterr().out
    assert "| 2026-12-01 |" in text and "| 2026-12-02 |" in text

    out = tmp_path / "out" / "trend.csv"
    out.parent.mkdir()
    argv = ["run_data_fetch_trend.py", "--dir", str(tmp_path), "--tail", "1"]
    argv += ["--format", "csv", "--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0].split(",") == BASE_COLUMNS + market_columns(["jp", "us"])
    assert len(lines) == 2 and lines[1].startswith("2026-12-02,6,1,3,1,2,1,0,1,0,1,")


def test_cli_empty_dir_prints_no_data(tmp_path, monkeypatch, capsys):
    import run_data_fetch_trend as cli

    monkeypatch.setattr(sys, "argv", ["run_data_fetch_trend.py", "--dir", str(tmp_path)])
    cli.main()
    assert capsys.readouterr().out == "データなし\n"
