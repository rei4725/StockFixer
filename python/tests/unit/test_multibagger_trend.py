"""reporting/multibagger_trend.py（月次 multibagger の記録の表）のテスト（#3590）。

記録は書く側の build_multibagger_record で作り、読む側と鍵がずれていないことを確かめる。
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from src.orchestration.jobs.multibagger_record import build_multibagger_record
from src.reporting.multibagger_trend import (
    RUN_COLUMNS,
    SYMBOL_COLUMNS,
    build_multibagger_runs,
    build_multibagger_symbols,
    format_multibagger_csv,
    format_multibagger_markdown,
    load_multibagger_records,
)
from src.screening.types import MultibaggerCandidate

JST = ZoneInfo("Asia/Tokyo")


def _candidate(symbol: str, score: float) -> MultibaggerCandidate:
    return MultibaggerCandidate(
        market="us",
        symbol=symbol,
        multibagger_score=score,
        trend_score=0.8,
        growth_score=0.7,
        quality_score=0.6,
        close=120.0,
        revenue_cagr_3y=0.30,
        roe=0.25,
        op_margin=0.20,
        net_margin=0.15,
        debt_to_equity=0.4,
        market_cap=5e9,
        fundamentals_missing=False,
    )


def _action(symbol: str, action: str) -> dict:
    return {
        "symbol": symbol,
        "action": action,
        "reason": "hold",
        "held_fraction": 1.0,
        "multiple": 1.5,
        "price": 150.0,
        "entry_price": 100.0,
    }


def _result(
    candidates: list[MultibaggerCandidate],
    actions: list[dict] | None = None,
    skipped: list[dict] | None = None,
    close_failed: list[str] | None = None,
) -> dict:
    return {
        "market": "us",
        "new_candidates": candidates,
        "position_actions": actions or [],
        "skipped_positions": skipped or [],
        "screen_failed": False,
        "fundamentals_failed": 1,
        "fundamentals_missing": 2,
        "fundamentals_stale": 3,
        "close_failed": close_failed or [],
        "notified": True,
    }


def _write(directory, stamp: datetime, record: dict) -> str:
    name = f"{stamp.strftime('%Y-%m-%d')}_{stamp.strftime('%H%M%S_%f')}.json"
    path = directory / name
    path.write_text(json.dumps(record), encoding="utf-8")
    return name


def _write_result(directory, stamp: datetime, result: dict) -> str:
    return _write(directory, stamp, build_multibagger_record(result, (), stamp))


def _two_runs(directory) -> None:
    first = datetime(2027, 1, 1, 4, 0, 1, 5, tzinfo=JST)
    second = datetime(2027, 2, 1, 4, 0, 2, 7, tzinfo=JST)
    _write_result(
        directory,
        first,
        _result(
            [_candidate("AAA", 0.9), _candidate("BBB", 0.8), _candidate("CCC", 0.7)],
            actions=[_action("XXX", "HOLD"), _action("YYY", "EXIT")],
        ),
    )
    _write_result(
        directory,
        second,
        _result(
            [_candidate("BBB", 0.85), _candidate("DDD", 0.6)],
            actions=[
                _action("XXX", "SCALE_OUT"),
                _action("ZZZ", "HOLD"),
                _action("WWW", "HOLD"),
            ],
            skipped=[{"symbol": "QQQ", "reason": "no_bars"}],
            close_failed=["YYY"],
        ),
    )


def test_two_runs_count_new_and_dropped_candidates(tmp_path):
    _two_runs(tmp_path)
    df = build_multibagger_runs(load_multibagger_records(str(tmp_path)))

    assert list(df.columns) == RUN_COLUMNS
    assert list(df["date"]) == ["2027-01-01", "2027-02-01"]
    assert list(df["market"]) == ["us", "us"]
    assert list(df["n_candidates"]) == [3, 2]
    # 2回目: DDD が新しく、AAA と CCC が消えた
    assert df.loc[1, "n_new"] == 1
    assert df.loc[1, "n_dropped"] == 2


def test_first_run_has_empty_in_out_counts(tmp_path):
    _two_runs(tmp_path)
    df = build_multibagger_runs(load_multibagger_records(str(tmp_path)))

    assert df.loc[0, "n_new"] is pd.NA
    assert df.loc[0, "n_dropped"] is pd.NA


def test_action_counts_and_other_columns(tmp_path):
    _two_runs(tmp_path)
    df = build_multibagger_runs(load_multibagger_records(str(tmp_path)))

    assert list(df["n_hold"]) == [1, 2]
    assert list(df["n_scale_out"]) == [0, 1]
    assert list(df["n_exit"]) == [1, 0]
    assert list(df["n_other_action"]) == [0, 0]
    assert list(df["n_skipped"]) == [0, 1]
    assert list(df["screen_failed"]) == [False, False]
    assert list(df["fundamentals_failed"]) == [1, 1]
    assert list(df["fundamentals_missing"]) == [2, 2]
    assert list(df["fundamentals_stale"]) == [3, 3]
    assert list(df["n_close_failed"]) == [0, 1]
    assert list(df["notified"]) == [True, True]


def test_symbol_table_counts_runs_and_keeps_last_score(tmp_path):
    _two_runs(tmp_path)
    df = build_multibagger_symbols(load_multibagger_records(str(tmp_path)))

    assert list(df.columns) == SYMBOL_COLUMNS
    rows = {r["symbol"]: r for r in df.to_dict("records")}
    assert set(rows) == {"AAA", "BBB", "CCC", "DDD"}
    assert rows["BBB"]["n_runs"] == 2
    assert rows["BBB"]["first_date"] == "2027-01-01"
    assert rows["BBB"]["last_date"] == "2027-02-01"
    assert rows["BBB"]["last_score"] == 0.85
    assert rows["AAA"]["n_runs"] == 1
    assert rows["AAA"]["last_date"] == "2027-01-01"
    # 載った回の多い順
    assert df.loc[0, "symbol"] == "BBB"


def test_two_runs_in_same_month_are_both_rows(tmp_path):
    first = datetime(2027, 1, 1, 4, 0, 0, 1, tzinfo=JST)
    again = datetime(2027, 1, 3, 9, 30, 0, 2, tzinfo=JST)
    _write_result(tmp_path, first, _result([_candidate("AAA", 0.9)]))
    _write_result(tmp_path, again, _result([_candidate("AAA", 0.95)]))
    df = build_multibagger_runs(load_multibagger_records(str(tmp_path)))

    assert list(df["date"]) == ["2027-01-01", "2027-01-03"]
    assert df.loc[1, "n_new"] == 0
    assert df.loc[1, "n_dropped"] == 0


def test_missing_keys_and_non_numbers_become_empty(tmp_path):
    stamp = datetime(2027, 1, 1, 4, 0, 0, 1, tzinfo=JST)
    record = build_multibagger_record(_result([_candidate("AAA", 0.9)]), (), stamp)
    del record["position_actions"]
    del record["notified"]
    record["candidates"] = "broken"
    record["fundamentals"] = {"failed": "x", "missing": True, "stale": 1.5}
    record["screen_failed"] = 1
    record["skipped_positions"] = None
    record["close_failed"] = {"a": 1}
    _write(tmp_path, stamp, record)
    second = datetime(2027, 2, 1, 4, 0, 0, 1, tzinfo=JST)
    _write_result(tmp_path, second, _result([_candidate("AAA", 0.9)]))

    df = build_multibagger_runs(load_multibagger_records(str(tmp_path)))
    first_row = df.loc[0]
    for column in [
        "n_candidates",
        "n_hold",
        "n_scale_out",
        "n_exit",
        "n_other_action",
        "n_skipped",
        "screen_failed",
        "fundamentals_failed",
        "fundamentals_missing",
        "fundamentals_stale",
        "n_close_failed",
        "notified",
    ]:
        assert first_row[column] is pd.NA, column
    # 前の回の候補が読めなければ、次の回の出入りも空にする
    assert df.loc[1, "n_new"] is pd.NA
    assert df.loc[1, "n_dropped"] is pd.NA
    # 候補の一覧が読めない回は銘柄の表に数えない
    symbols = build_multibagger_symbols(load_multibagger_records(str(tmp_path)))
    assert symbols.loc[0, "n_runs"] == 1
    assert symbols.loc[0, "first_date"] == "2027-02-01"


def test_unknown_action_and_bad_candidate_rows(tmp_path):
    stamp = datetime(2027, 1, 1, 4, 0, 0, 1, tzinfo=JST)
    record = build_multibagger_record(
        _result([_candidate("AAA", 0.9)], actions=[_action("XXX", "HOLD")]), (), stamp
    )
    record["position_actions"].append({"symbol": "ZZZ", "action": "WHAT"})
    record["position_actions"].append("not a dict")
    record["candidates"].append({"symbol": 5, "score": 1.0})
    record["candidates"][0]["score"] = "high"
    _write(tmp_path, stamp, record)

    records = load_multibagger_records(str(tmp_path))
    runs = build_multibagger_runs(records)
    assert runs.loc[0, "n_hold"] == 1
    assert runs.loc[0, "n_other_action"] == 2
    assert runs.loc[0, "n_candidates"] == 1
    symbols = build_multibagger_symbols(records)
    assert list(symbols["symbol"]) == ["AAA"]
    assert symbols["last_score"].isna().all()


def test_broken_json_and_wrong_names_are_skipped_with_warning(tmp_path, caplog):
    _two_runs(tmp_path)
    (tmp_path / "2027-03-01_040000_000001.json").write_text("{broken", encoding="utf-8")
    (tmp_path / "2027-03-02_040000_000001.json").write_text("[1, 2]", encoding="utf-8")
    (tmp_path / "notes.json").write_text("{}", encoding="utf-8")
    (tmp_path / "2027-03-03.json").write_text("{}", encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        records = load_multibagger_records(str(tmp_path))

    assert [r["run"] for r in records] == [
        "2027-01-01_040001_000005",
        "2027-02-01_040002_000007",
    ]
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 4


def test_empty_dir_prints_no_data(tmp_path):
    records = load_multibagger_records(str(tmp_path))
    assert format_multibagger_markdown(build_multibagger_runs(records)) == "データなし"
    assert format_multibagger_markdown(build_multibagger_symbols(records)) == "データなし"
    missing = load_multibagger_records(str(tmp_path / "nothing"))
    assert format_multibagger_markdown(build_multibagger_runs(missing)) == "データなし"


def test_csv_writes_null_for_empty(tmp_path):
    _two_runs(tmp_path)
    text = format_multibagger_csv(build_multibagger_runs(load_multibagger_records(str(tmp_path))))
    lines = text.splitlines()
    assert lines[0] == ",".join(RUN_COLUMNS)
    first = dict(zip(RUN_COLUMNS, lines[1].split(",")))
    assert first["n_new"] == "null"
    assert first["n_candidates"] == "3"
