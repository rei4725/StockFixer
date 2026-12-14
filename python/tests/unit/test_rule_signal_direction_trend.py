"""ルールのシグナルの向きの日ごとの表のテスト（#3282）。"""

import logging
import math
from datetime import date

import pandas as pd

from src.reporting.rule_signal_direction_trend import (
    ALL_RULES,
    COLUMNS,
    build_rule_signal_direction_trend,
    format_rule_signal_direction_csv,
    format_rule_signal_direction_markdown,
    window_start,
)


def _signals(rows: list[tuple[date, str, str, int]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "signal_date": d,
                "market": "jp",
                "symbol": symbol,
                "rule_name": rule,
                "signal": signal,
                "price": 100.0,
                "app_version": None,
            }
            for d, symbol, rule, signal in rows
        ]
    )


D1 = date(2026, 12, 10)
D2 = date(2026, 12, 11)


def _row(df: pd.DataFrame, signal_date: str, rule: str) -> pd.Series:
    hit = df[(df["signal_date"] == signal_date) & (df["rule_name"] == rule)]
    assert len(hit) == 1
    return hit.iloc[0]


def _sample() -> pd.DataFrame:
    return _signals(
        [
            (D1, "1301", "rsi", 1),
            (D1, "1302", "rsi", -1),
            (D1, "1303", "rsi", -1),
            (D1, "1304", "rsi", 0),
            (D1, "1301", "macd", 0),
            (D1, "1302", "macd", 0),
            (D2, "1301", "rsi", -1),
            (D2, "1301", "macd", 1),
        ]
    )


def test_counts_per_day_and_rule():
    df = build_rule_signal_direction_trend(_sample())
    rsi = _row(df, "2026-12-10", "rsi")
    assert (rsi["n_buy"], rsi["n_sell"], rsi["n_hold"], rsi["n_total"]) == (1, 2, 1, 4)
    assert math.isclose(rsi["sell_share"], 2 / 3)
    macd2 = _row(df, "2026-12-11", "macd")
    assert (macd2["n_buy"], macd2["n_sell"], macd2["n_hold"], macd2["n_total"]) == (1, 0, 0, 1)
    assert macd2["sell_share"] == 0.0


def test_sell_share_is_empty_when_no_buy_or_sell():
    df = build_rule_signal_direction_trend(_sample())
    macd = _row(df, "2026-12-10", "macd")
    assert macd["n_hold"] == 2
    assert pd.isna(macd["sell_share"])
    # 0 と空を分ける
    assert not pd.isna(_row(df, "2026-12-11", "macd")["sell_share"])
    csv_lines = format_rule_signal_direction_csv(df).splitlines()
    macd_line = next(line for line in csv_lines if line.startswith("2026-12-10,macd,"))
    assert macd_line.endswith(",")
    zero_line = next(line for line in csv_lines if line.startswith("2026-12-11,macd,"))
    assert zero_line.endswith(",0.0")


def test_all_row_is_sum_of_rules_on_same_day():
    df = build_rule_signal_direction_trend(_sample())
    for day in ("2026-12-10", "2026-12-11"):
        rules = df[(df["signal_date"] == day) & (df["rule_name"] != ALL_RULES)]
        total = _row(df, day, ALL_RULES)
        for column in ("n_buy", "n_sell", "n_hold", "n_total"):
            assert total[column] == rules[column].sum()
    all1 = _row(df, "2026-12-10", ALL_RULES)
    assert math.isclose(all1["sell_share"], 2 / 3)
    all2 = _row(df, "2026-12-11", ALL_RULES)
    assert math.isclose(all2["sell_share"], 0.5)


def test_rows_before_window_are_dropped():
    df = build_rule_signal_direction_trend(_sample(), start=D2)
    assert set(df["signal_date"]) == {"2026-12-11"}
    assert window_start(date(2026, 12, 14), 28) == date(2026, 11, 16)


def test_window_accepts_timestamp_dates():
    signals = _sample()
    signals["signal_date"] = pd.to_datetime(signals["signal_date"])
    df = build_rule_signal_direction_trend(signals, start=D2)
    assert set(df["signal_date"]) == {"2026-12-11"}


def test_empty_input_returns_empty_table_with_columns():
    for empty in (pd.DataFrame(), _signals([])):
        df = build_rule_signal_direction_trend(empty)
        assert df.empty
        assert list(df.columns) == list(COLUMNS)
    assert format_rule_signal_direction_markdown(df) == "データなし"


def test_unknown_signal_values_are_not_counted_and_warned(caplog):
    signals = _signals(
        [
            (D1, "1301", "rsi", 1),
            (D1, "1302", "rsi", 2),
            (D1, "1303", "rsi", -1),
        ]
    )
    signals.loc[3] = [D1, "jp", "1304", "rsi", None, 100.0, None]
    with caplog.at_level(logging.WARNING):
        df = build_rule_signal_direction_trend(signals)
    rsi = _row(df, "2026-12-10", "rsi")
    assert (rsi["n_buy"], rsi["n_sell"], rsi["n_hold"], rsi["n_total"]) == (1, 1, 0, 2)
    assert "2" in caplog.text
    assert "数えない" in caplog.text


def test_markdown_has_header_and_blank_share():
    df = build_rule_signal_direction_trend(_sample())
    text = format_rule_signal_direction_markdown(df)
    assert text.splitlines()[0] == "| " + " | ".join(COLUMNS) + " |"
    assert "| 2026-12-10 | macd | 0 | 0 | 2 | 2 |  |" in text
