"""ルールの採点の行の超過の騰落の表（#3281）のテスト。"""

from datetime import date

import pandas as pd
import pytest

from src.reporting.rule_excess_trend import (
    EXCESS_TREND_COLUMNS,
    build_rule_excess_trend,
    filter_signal_window,
    format_rule_excess_markdown,
)


def _row(day, rule, signal, horizon, hit, signed_return, excess):
    return {
        "signal_date": day,
        "market": "jp",
        "symbol": "7203",
        "rule_name": rule,
        "signal": signal,
        "horizon": horizon,
        "hit": hit,
        "baseline": 0.5,
        "signed_return": signed_return,
        "signed_excess_return": excess,
        "app_version": "1.0.0",
        "scored_at": pd.Timestamp("2026-12-14 08:00"),
    }


def _sample() -> pd.DataFrame:
    d = date(2026, 12, 10)
    return pd.DataFrame(
        [
            _row(d, "rsi", 1, 1, True, 0.02, 0.01),
            _row(d, "rsi", 1, 1, False, -0.01, None),
            _row(d, "rsi", 1, 1, True, 0.03, 0.02),
            _row(d, "rsi", -1, 1, True, 0.01, -0.005),
            _row(d, "macd", 1, 1, False, -0.02, -0.01),
            _row(d, "macd", 1, 5, True, 0.04, 0.03),
        ]
    )


def _pick(df: pd.DataFrame, rule: str, direction: str, horizon: int) -> pd.Series:
    sub = df[
        (df["rule_name"] == rule) & (df["direction"] == direction) & (df["horizon"] == horizon)
    ]
    assert len(sub) == 1
    return sub.iloc[0]


def test_counts_and_means_by_rule_direction_horizon():
    table = build_rule_excess_trend(_sample())
    assert list(table.columns) == EXCESS_TREND_COLUMNS

    rsi_buy = _pick(table, "rsi", "buy", 1)
    assert rsi_buy["n"] == 3
    assert rsi_buy["hit_rate"] == pytest.approx(2 / 3)
    assert rsi_buy["mean_signed_return"] == pytest.approx((0.02 - 0.01 + 0.03) / 3)

    rsi_sell = _pick(table, "rsi", "sell", 1)
    assert rsi_sell["n"] == 1
    assert rsi_sell["hit_rate"] == pytest.approx(1.0)
    assert rsi_sell["mean_signed_excess_return"] == pytest.approx(-0.005)

    macd_h5 = _pick(table, "macd", "buy", 5)
    assert macd_h5["n"] == 1
    assert macd_h5["mean_signed_return"] == pytest.approx(0.04)


def test_null_excess_counts_in_n_but_not_in_excess():
    rsi_buy = _pick(build_rule_excess_trend(_sample()), "rsi", "buy", 1)
    assert rsi_buy["n"] == 3
    assert rsi_buy["n_excess"] == 2
    assert rsi_buy["mean_signed_excess_return"] == pytest.approx((0.01 + 0.02) / 2)


def test_all_null_excess_gives_zero_and_nan():
    d = date(2026, 12, 10)
    df = pd.DataFrame([_row(d, "rsi", 1, 1, True, 0.02, None)])
    rsi_buy = _pick(build_rule_excess_trend(df), "rsi", "buy", 1)
    assert rsi_buy["n_excess"] == 0
    assert pd.isna(rsi_buy["mean_signed_excess_return"])


def test_window_drops_rows_outside_days():
    df = pd.DataFrame(
        [
            _row(date(2026, 11, 15), "rsi", 1, 1, True, 0.02, 0.01),
            _row(date(2026, 11, 16), "rsi", 1, 1, True, 0.02, 0.01),
            _row(date(2026, 12, 14), "rsi", 1, 1, False, -0.01, -0.02),
        ]
    )
    kept = filter_signal_window(df, days=28, as_of=date(2026, 12, 14))
    assert sorted(kept["signal_date"]) == [date(2026, 11, 16), date(2026, 12, 14)]
    assert len(filter_signal_window(df, days=0, as_of=date(2026, 12, 14))) == 3


def test_window_accepts_timestamp_signal_date():
    df = pd.DataFrame([_row(pd.Timestamp("2026-11-01"), "rsi", 1, 1, True, 0.02, 0.01)])
    assert filter_signal_window(df, days=28, as_of=date(2026, 12, 14)).empty


def test_empty_input_returns_empty_table_with_columns():
    table = build_rule_excess_trend(pd.DataFrame())
    assert table.empty
    assert list(table.columns) == EXCESS_TREND_COLUMNS
    assert format_rule_excess_markdown(table) == "データなし"


def test_overall_rows_match_sum_of_rule_rows():
    table = build_rule_excess_trend(_sample())
    rules = table[table["rule_name"] != "overall"]
    overall = table[table["rule_name"] == "overall"]
    assert len(overall) == 3  # buy h1・buy h5・sell h1
    for _, o in overall.iterrows():
        sub = rules[(rules["direction"] == o["direction"]) & (rules["horizon"] == o["horizon"])]
        assert o["n"] == sub["n"].sum()
        assert o["n_excess"] == sub["n_excess"].sum()
        hits = (sub["hit_rate"] * sub["n"]).sum()
        assert o["hit_rate"] == pytest.approx(hits / sub["n"].sum())
        ret = (sub["mean_signed_return"] * sub["n"]).sum()
        assert o["mean_signed_return"] == pytest.approx(ret / sub["n"].sum())
        exc_sub = sub[sub["n_excess"] > 0]
        exc = (exc_sub["mean_signed_excess_return"] * exc_sub["n_excess"]).sum()
        assert o["mean_signed_excess_return"] == pytest.approx(exc / sub["n_excess"].sum())

    buy_h1 = _pick(table, "overall", "buy", 1)
    assert buy_h1["n"] == 4
    assert buy_h1["n_excess"] == 3
    assert buy_h1["mean_signed_excess_return"] == pytest.approx((0.01 + 0.02 - 0.01) / 3)


def test_overall_rows_come_after_rule_rows():
    table = build_rule_excess_trend(_sample())
    names = list(table["rule_name"])
    assert names[-3:] == ["overall"] * 3
    assert "overall" not in names[:-3]


def test_markdown_formats_numbers():
    text = format_rule_excess_markdown(build_rule_excess_trend(_sample()))
    assert text.splitlines()[0].startswith("| rule_name | direction | horizon | n |")
    assert "0.6667" in text
