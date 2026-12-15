"""内訳の流れの表が市場ごとの業種の内訳 by_market_sector を読むテスト（#3335）。

by_market_sector（{市場: {業種: 物差し}}）を持つ JSON と持たない前の JSON を混ぜて渡し、
新しい種類 market_sector の行が市場ごと・業種ごとに出て、持たない日の行が出ないことと、
要約が同じ業種の jp と us を別の行にすることを確かめる。期待値は下の偽の入力から手で計算した値。
"""

import json

import pytest

from src.reporting.accuracy_breakdown_trend import (
    BREAKDOWN_KINDS,
    load_breakdown_trend,
    summarize_breakdown_trend,
)


def _bucket(n, acc, corr=None):
    return {"n_scored": n, "direction_accuracy": acc, "rank_corr": corr}


def _write(dir_path, day, section):
    report = {"date": day, "models": {"production": {"1": section}}}
    (dir_path / f"{day}.json").write_text(json.dumps(report), encoding="utf-8")


def _old_section():
    # by_market_sector の無い前の JSON。by_sector は jp と us を混ぜた値
    return {"by_sector": {"Tech": _bucket(30, 0.5)}}


def _new_section(jp_n, jp_acc, us_n, us_acc):
    return {
        "by_sector": {"Tech": _bucket(jp_n + us_n, 0.5)},
        "by_market_sector": {
            "jp": {"Tech": _bucket(jp_n, jp_acc, 0.1)},
            "us": {"Tech": _bucket(us_n, us_acc, 0.2), "Energy": _bucket(5, 0.6)},
        },
    }


def test_market_sector_kind_is_selectable():
    assert BREAKDOWN_KINDS["market_sector"] == "by_market_sector"


def test_market_sector_rows_match_json_and_skip_days_without_it(tmp_path):
    _write(tmp_path, "2026-12-11", _old_section())
    _write(tmp_path, "2026-12-15", _new_section(10, 0.8, 20, 0.4))

    df = load_breakdown_trend(str(tmp_path), kind="market_sector")

    assert list(df["date"]) == ["2026-12-15"] * 3
    assert list(df["bucket"]) == ["jp:Tech", "us:Energy", "us:Tech"]
    assert set(df["kind"]) == {"market_sector"}
    rows = {row["bucket"]: row for _, row in df.iterrows()}
    assert rows["jp:Tech"]["n_scored"] == 10
    assert rows["jp:Tech"]["direction_accuracy"] == pytest.approx(0.8)
    assert rows["jp:Tech"]["rank_corr"] == pytest.approx(0.1)
    assert rows["us:Tech"]["n_scored"] == 20
    assert rows["us:Tech"]["direction_accuracy"] == pytest.approx(0.4)
    assert rows["us:Energy"]["n_scored"] == 5


def test_market_sector_summary_splits_markets(tmp_path):
    _write(tmp_path, "2026-12-11", _old_section())
    _write(tmp_path, "2026-12-15", _new_section(10, 0.8, 20, 0.4))
    _write(tmp_path, "2026-12-16", _new_section(30, 0.6, 10, 0.2))

    df = load_breakdown_trend(str(tmp_path), kind="market_sector")
    summary = summarize_breakdown_trend(df, window=5)

    by_bucket = {row["bucket"]: row for _, row in summary.iterrows()}
    assert set(by_bucket) == {"jp:Tech", "us:Tech", "us:Energy"}
    # jp: (0.8*10 + 0.6*30) / 40 = 0.65
    assert by_bucket["jp:Tech"]["direction_accuracy_wavg"] == pytest.approx(0.65)
    assert by_bucket["jp:Tech"]["n_scored_total"] == 40
    # us: (0.4*20 + 0.2*10) / 30 = 1/3
    assert by_bucket["us:Tech"]["direction_accuracy_wavg"] == pytest.approx(10 / 30)
    assert by_bucket["us:Tech"]["n_scored_total"] == 30
    assert by_bucket["jp:Tech"]["first_date"] == "2026-12-15"
    assert by_bucket["jp:Tech"]["n_days"] == 2


def test_sector_kind_is_unchanged_by_market_sector(tmp_path):
    _write(tmp_path, "2026-12-11", _old_section())
    _write(tmp_path, "2026-12-15", _new_section(10, 0.8, 20, 0.4))

    df = load_breakdown_trend(str(tmp_path), kind="sector")
    assert list(df["bucket"]) == ["Tech", "Tech"]
    assert list(df["n_scored"]) == [30, 30]
