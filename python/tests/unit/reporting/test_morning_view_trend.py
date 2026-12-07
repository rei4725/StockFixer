"""morning_view_trend（朝の目線の記録の日ごとの表）のテスト（#2806）。"""

from datetime import date

import pandas as pd

from src.reporting.morning_view import ViewRecord, tally
from src.reporting.morning_view_trend import (
    COLUMNS,
    HIT_COLUMNS,
    build_morning_view_trend,
    format_morning_view_csv,
    format_morning_view_markdown,
    tail_days,
)


def _records() -> list[ViewRecord]:
    # わざと日の順を崩して渡す
    return [
        ViewRecord(date(2026, 12, 3), "up", "fallback", "up", None),  # 答え合わせ前
        ViewRecord(date(2026, 11, 26), "down", "fallback", "down", -1.25),  # 当たり
        ViewRecord(date(2026, 11, 27), "up", "claude", "down", -0.5),  # 外れ（先物は当たり）
        ViewRecord(date(2026, 11, 30), "up", "claude", "up", 0.0),  # 引き分け
        ViewRecord(date(2026, 12, 1), "down", "fallback", "up", 0.8),  # 外れ（先物は当たり）
        ViewRecord(date(2026, 12, 2), "up", "claude", "up", 1.5),  # 当たり
    ]


def test_rows_are_one_per_day_in_day_order():
    df = build_morning_view_trend(_records())
    assert list(df.columns) == COLUMNS
    assert len(df) == 6
    assert list(df["day"]) == [
        "2026-11-26",
        "2026-11-27",
        "2026-11-30",
        "2026-12-01",
        "2026-12-02",
        "2026-12-03",
    ]
    assert list(df["view"]) == ["down", "up", "up", "down", "up", "up"]
    assert list(df["source"]) == ["fallback", "claude", "claude", "fallback", "claude", "fallback"]
    assert list(df["futures_view"]) == ["down", "down", "up", "up", "up", "up"]


def test_outcome_and_hits_per_day():
    df = build_morning_view_trend(_records())
    rows = {r["day"]: r for r in df.to_dict("records")}

    hit = rows["2026-11-26"]
    assert hit["actual_change_pct"] == -1.25
    assert hit["outcome"] == "down"
    assert hit["view_hit"] is True
    assert hit["futures_hit"] is True
    assert hit["always_up_hit"] is False

    miss = rows["2026-11-27"]
    assert miss["outcome"] == "down"
    assert miss["view_hit"] is False
    assert miss["futures_hit"] is True
    assert miss["always_up_hit"] is False

    miss2 = rows["2026-12-01"]
    assert miss2["outcome"] == "up"
    assert miss2["view_hit"] is False
    assert miss2["futures_hit"] is True
    assert miss2["always_up_hit"] is True

    up_hit = rows["2026-12-02"]
    assert up_hit["outcome"] == "up"
    assert up_hit["view_hit"] is True
    assert up_hit["always_up_hit"] is True


def test_draw_and_unjudged_days_leave_outcome_and_hits_missing():
    df = build_morning_view_trend(_records())
    draw = df[df["day"] == "2026-11-30"].iloc[0]
    assert draw["actual_change_pct"] == 0.0
    assert draw["outcome"] is None
    for column in HIT_COLUMNS:
        assert draw[column] is pd.NA

    pending = df[df["day"] == "2026-12-03"].iloc[0]
    assert pd.isna(pending["actual_change_pct"])
    assert pending["outcome"] is None
    for column in HIT_COLUMNS:
        assert pending[column] is pd.NA


def test_hit_counts_match_tally_over_whole_period():
    records = _records()
    df = build_morning_view_trend(records)
    t = tally(records)
    pairs = {
        "view_hit": t.view,
        "futures_hit": t.futures,
        "always_up_hit": t.always_up,
    }
    for column, wl in pairs.items():
        values = df[column].dropna()
        assert int((values == True).sum()) == wl.wins  # noqa: E712
        assert int((values == False).sum()) == wl.losses  # noqa: E712
    assert int(df["outcome"].notna().sum()) == t.judged
    assert int((df["source"] == "fallback").sum()) == t.fallback_days
    assert len(df) == t.announced_days


def test_empty_records_give_empty_table():
    df = build_morning_view_trend([])
    assert list(df.columns) == COLUMNS
    assert df.empty
    assert format_morning_view_markdown(df) == "データなし"


def test_tail_days_keeps_last_days():
    df = tail_days(build_morning_view_trend(_records()), 2)
    assert list(df["day"]) == ["2026-12-02", "2026-12-03"]
    assert tail_days(build_morning_view_trend(_records()), 0).empty


def test_markdown_and_csv_write_missing_as_null():
    df = build_morning_view_trend(_records())
    md = format_morning_view_markdown(df)
    lines = md.splitlines()
    assert lines[0] == "| " + " | ".join(COLUMNS) + " |"
    assert (
        lines[2] == "| 2026-11-26 | down | fallback | down | -1.25 | down | True | True | False |"
    )
    assert lines[4] == "| 2026-11-30 | up | claude | up | 0 | null | null | null | null |"
    assert lines[7] == "| 2026-12-03 | up | fallback | up | null | null | null | null | null |"

    csv_lines = format_morning_view_csv(df).splitlines()
    assert csv_lines[0] == ",".join(COLUMNS)
    assert csv_lines[-1] == "2026-12-03,up,fallback,up,null,null,null,null,null"
