"""ドリフトチェックの記録の、銘柄ごとの表のテスト（#2291）。"""

import json

from src.reporting.drift_check_symbol_trend import (
    SYMBOL_TREND_COLUMNS,
    format_drift_symbol_trend_csv,
    format_drift_symbol_trend_markdown,
    load_drift_symbol_trend,
)


def _entry(market: str, symbol: str, disposition: str, mae: float, hit: float) -> dict:
    return {
        "market": market,
        "symbol": symbol,
        "mean_abs_error": mae,
        "direction_accuracy": hit,
        "mae_over": True,
        "hit_rate_over": False,
        "disposition": disposition,
    }


def _write(tmp_path, date: str, entries) -> None:
    payload = {"date": date, "n_evaluated": 10, "triggered_symbols": entries}
    (tmp_path / f"{date}.json").write_text(json.dumps(payload), encoding="utf-8")


def _three_days(tmp_path) -> None:
    _write(
        tmp_path,
        "2026-11-23",
        [
            _entry("us", "LITE", "retrained", 0.05, 0.4),
            _entry("us", "MRVL", "over_cap", 0.04, 0.5),
        ],
    )
    _write(tmp_path, "2026-11-24", None)
    _write(
        tmp_path,
        "2026-11-25",
        [
            _entry("us", "LITE", "fresh_skipped", 0.06, 0.3),
            _entry("jp", "7203", "retrain_failed", 0.035, 0.45),
            _entry("us", "SNDK", "fresh_skipped", 0.07, 0.2),
        ],
    )


def test_symbols_are_counted_across_days_and_sorted(tmp_path):
    """同じ銘柄の日の数・扱いごとの数・最初と最後の日・最後の日の値を数え、多い順に並べる。"""
    _three_days(tmp_path)

    result = load_drift_symbol_trend(str(tmp_path))

    assert result.n_days_with_list == 2
    assert result.n_days_without_list == 1
    assert result.days_without_list == ["2026-11-24"]
    df = result.table
    assert list(df.columns) == SYMBOL_TREND_COLUMNS
    assert list(zip(df["market"], df["symbol"])) == [
        ("us", "LITE"),
        ("jp", "7203"),
        ("us", "MRVL"),
        ("us", "SNDK"),
    ]
    lite = df.iloc[0].to_dict()
    assert lite["n_days"] == 2
    assert lite["first_date"] == "2026-11-23"
    assert lite["last_date"] == "2026-11-25"
    assert lite["n_fresh_skipped"] == 1
    assert lite["n_retrained"] == 1
    assert lite["n_retrain_failed"] == 0
    assert lite["n_over_cap"] == 0
    assert lite["n_other"] == 0
    assert lite["last_mean_abs_error"] == 0.06
    assert lite["last_direction_accuracy"] == 0.3
    mrvl = df.iloc[2].to_dict()
    assert (mrvl["n_days"], mrvl["n_over_cap"], mrvl["last_date"]) == (1, 1, "2026-11-23")
    assert df.iloc[1]["n_retrain_failed"] == 1


def test_unknown_disposition_and_duplicates_in_a_day(tmp_path):
    """知らない扱いは n_other に数え、同じ日の重なりは1日と数える。"""
    _write(
        tmp_path,
        "2026-11-26",
        [
            _entry("us", "A", "something", 0.05, 0.4),
            _entry("us", "A", "something", 0.05, 0.4),
        ],
    )

    row = load_drift_symbol_trend(str(tmp_path)).table.iloc[0].to_dict()

    assert (row["n_days"], row["n_other"], row["n_fresh_skipped"]) == (1, 1, 0)


def test_missing_values_and_empty_records(tmp_path):
    """最後の日の値の欠けは null と出し、記録が無ければ「データなし」と見出しだけの CSV。"""
    assert format_drift_symbol_trend_markdown(load_drift_symbol_trend(str(tmp_path)).table) == (
        "データなし"
    )
    empty_csv = format_drift_symbol_trend_csv(load_drift_symbol_trend(str(tmp_path)).table)
    assert empty_csv.strip() == ",".join(SYMBOL_TREND_COLUMNS)

    entry = _entry("us", "A", "fresh_skipped", 0.05, 0.4)
    entry["direction_accuracy"] = None
    _write(tmp_path, "2026-11-26", [entry])
    df = load_drift_symbol_trend(str(tmp_path)).table

    assert format_drift_symbol_trend_csv(df).splitlines()[1].endswith(",0.05,null")
    last = format_drift_symbol_trend_markdown(df).splitlines()[-1]
    assert last.startswith("| us | A | 1 | 2026-11-26 | 2026-11-26 | 1 | 0 |")
    assert last.endswith("| 0.05 | null |")


def test_empty_list_day_counts_as_day_with_list(tmp_path):
    """超えた銘柄が0の日（空の一覧）は、一覧の無い日に数えない。"""
    _write(tmp_path, "2026-11-26", [])
    _write(tmp_path, "2026-11-27", "broken")

    result = load_drift_symbol_trend(str(tmp_path))

    assert (result.n_days_with_list, result.n_days_without_list) == (1, 1)
    assert result.table.empty


def _write_record(tmp_path, date: str, record: dict) -> None:
    (tmp_path / f"{date}.json").write_text(json.dumps(record), encoding="utf-8")


def test_zero_evaluated_day_is_not_counted_as_day_with_list(tmp_path):
    """判定した銘柄が0の日は、一覧のある日に数えず判定していない日に入れる（#3435）。"""
    _write(tmp_path, "2026-12-04", [_entry("us", "LITE", "retrained", 0.05, 0.4)])
    _write_record(
        tmp_path,
        "2026-12-15",
        {
            "n_evaluated": 0,
            "triggered_symbols": [],
            "not_evaluated": {"reason": "below_min_samples_after_boundary"},
        },
    )
    # 12-07 のように理由の鍵が無くても、n_evaluated が0なら判定していない日
    _write_record(tmp_path, "2026-12-07", {"n_evaluated": 0, "triggered_symbols": []})

    result = load_drift_symbol_trend(str(tmp_path))

    assert result.n_days_with_list == 1
    assert result.n_days_without_list == 0
    assert result.days_not_evaluated == ["2026-12-07", "2026-12-15"]
    assert result.n_days_not_evaluated == 2
    assert list(result.table["symbol"]) == ["LITE"]
    assert result.table.iloc[0]["n_days"] == 1


def test_not_evaluated_key_alone_marks_day_not_evaluated(tmp_path):
    """n_evaluated が無くても not_evaluated のある日は判定していない日に入れる。"""
    _write_record(
        tmp_path, "2026-12-09", {"triggered_symbols": [], "not_evaluated": {"reason": "x"}}
    )

    result = load_drift_symbol_trend(str(tmp_path))

    assert (result.n_days_with_list, result.n_days_not_evaluated) == (0, 1)
