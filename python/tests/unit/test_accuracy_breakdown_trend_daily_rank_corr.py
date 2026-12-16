"""採点の内訳の表が区分ごとの daily_rank_corr とその束ね方の印を読むテスト（#3419）。

by_sector と by_magnitude の区分は jp と us を混ぜた行で数えるので、区分の rank_corr は市場の
間の水準の差を銘柄の並べに数える。市場と取引日ごとの平均の daily_rank_corr を表と要約に出し、
束ね方の印 daily_rank_corr_basis（印の無い古い JSON は predicted_at）ごとに要約を分ける。
期待値は下の偽の入力から手で計算した値で書く。
"""

import json

import pandas as pd
import pytest

from src.reporting.accuracy_breakdown_trend import load_breakdown_trend, summarize_breakdown_trend

_SINCE = "2026-12-01T00:00:00+00:00"


def _split_market_q1():
    """jp と us のどちらも市場の中では逆に並び、市場の間の水準の差だけで混ぜると正になる行。"""
    jp = pd.DataFrame({"pred": [1.0, 2.0, 3.0], "actual": [12.0, 11.0, 10.0]})
    us = pd.DataFrame({"pred": [-3.0, -2.0, -1.0], "actual": [-8.0, -9.0, -10.0]})
    jp_corr = float(jp["pred"].corr(jp["actual"], method="spearman"))
    us_corr = float(us["pred"].corr(us["actual"], method="spearman"))
    pooled = pd.concat([jp, us])
    pooled_corr = float(pooled["pred"].corr(pooled["actual"], method="spearman"))
    return pooled_corr, (jp_corr + us_corr) / 2


def _write(dir_path, day, bucket_values, basis=None):
    section = {
        "version_since": _SINCE,
        "by_magnitude": {"q1": bucket_values},
        "by_sector": {"Tech": dict(bucket_values)},
    }
    report = {"date": day, "models": {"production": {"1": section}}}
    if basis is not None:
        report["daily_rank_corr_basis"] = basis
    (dir_path / f"{day}.json").write_text(json.dumps(report), encoding="utf-8")


def test_split_market_bucket_reports_negative_daily_rank_corr(tmp_path):
    pooled_corr, daily_corr = _split_market_q1()
    assert pooled_corr > 0 > daily_corr
    _write(
        tmp_path,
        "2026-12-15",
        {"n_scored": 6, "rank_corr": pooled_corr, "daily_rank_corr": daily_corr},
        basis="market_day",
    )

    df = load_breakdown_trend(str(tmp_path), kind="magnitude")
    row = df.iloc[0]
    assert row["rank_corr"] == pytest.approx(pooled_corr)  # 混ぜた方は名前も値も変えない
    assert row["daily_rank_corr"] == pytest.approx(-1.0)
    assert row["daily_rank_corr"] < 0
    assert row["daily_rank_corr_basis"] == "market_day"

    summary = summarize_breakdown_trend(df, window=5)
    assert summary.iloc[0]["daily_rank_corr_wavg"] == pytest.approx(-1.0)
    assert summary.iloc[0]["rank_corr_wavg"] == pytest.approx(pooled_corr)
    assert summary.iloc[0]["daily_rank_corr_basis"] == "market_day"


@pytest.mark.parametrize("kind", ["sector", "magnitude"])
def test_summary_splits_legacy_and_market_day_basis(tmp_path, kind):
    # 12-14・12-15 は印の無い古い JSON、12-16・12-17 は market_day
    days = [
        ("2026-12-14", None, 0.40),
        ("2026-12-15", None, 0.20),
        ("2026-12-16", "market_day", -0.10),
        ("2026-12-17", "market_day", -0.30),
    ]
    for day, basis, value in days:
        _write(tmp_path, day, {"n_scored": 10, "rank_corr": 0.5, "daily_rank_corr": value}, basis)

    df = load_breakdown_trend(str(tmp_path), kind=kind)
    assert list(df["daily_rank_corr_basis"]) == [
        "predicted_at",
        "predicted_at",
        "market_day",
        "market_day",
    ]

    summary = summarize_breakdown_trend(df, window=5)
    assert len(summary) == 2
    by_basis = {row["daily_rank_corr_basis"]: row for _, row in summary.iterrows()}
    # (-0.10*10 + -0.30*10) / 20 = -0.20。古い束ね方の日の 0.40・0.20 は入らない
    assert by_basis["market_day"]["daily_rank_corr_wavg"] == pytest.approx(-0.20)
    assert by_basis["market_day"]["n_days"] == 2
    assert by_basis["predicted_at"]["daily_rank_corr_wavg"] == pytest.approx(0.30)
    assert by_basis["predicted_at"]["rank_corr_wavg"] == pytest.approx(0.5)


def test_columns_put_daily_rank_corr_basis_before_magnitude_basis(tmp_path):
    _write(tmp_path, "2026-12-15", {"n_scored": 10, "rank_corr": 0.1}, basis="market_day")
    df = load_breakdown_trend(str(tmp_path), kind="sector")
    columns = list(df.columns)
    i = columns.index("daily_rank_corr_basis")
    assert columns[i - 1 : i + 4] == [
        "bucket",
        "daily_rank_corr_basis",
        "magnitude_basis",
        "majority_basis",
        "n_scored",
    ]
    assert columns[-3:] == ["rank_corr", "daily_rank_corr", "version_since"]
    summary = summarize_breakdown_trend(df, window=5)
    columns = list(summary.columns)
    i = columns.index("daily_rank_corr_basis")
    assert columns[i : i + 3] == ["daily_rank_corr_basis", "magnitude_basis", "majority_basis"]
    assert columns[-3:] == ["rank_corr_wavg", "daily_rank_corr_wavg", "version_since"]
