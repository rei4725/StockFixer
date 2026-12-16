"""採点の流れの表が多数派の基準の数え方の印 majority_basis で日を分けるテスト（#3412）。

印の無い前の JSON（市場を混ぜた多数派の基準）と、majority_basis が market の JSON が
同じ版の境の中に並ぶとき、基準と基準差の移動平均と重み付き平均を同じ平均に入れない。
1市場だけの行（by_market・market_sector）は数え方で値が変わらないので分けない。
期待値は下の偽の入力から手で計算した値で書く。
"""

import json

import pytest

from src.reporting.accuracy_breakdown_trend import load_breakdown_trend, summarize_breakdown_trend
from src.reporting.accuracy_trend import (
    build_four_week_trend,
    load_accuracy_reports,
    load_accuracy_trend,
)

_SINCE = "2026-12-01T00:00:00+00:00"


def _metrics(acc, majority, gap, basis=None, n=10):
    values = {
        "n_scored": n,
        "direction_accuracy": acc,
        "majority_baseline_accuracy": majority,
        "hit_rate_minus_majority": gap,
    }
    if basis is not None:
        values["majority_basis"] = basis
    return values


def _write_days(dir_path):
    """12-14・12-15 は印の無い前の JSON、12-16・12-17 は majority_basis が market。"""
    days = [
        ("2026-12-14", None, 0.60, 0.10),
        ("2026-12-15", None, 0.70, 0.20),
        ("2026-12-16", "market", 0.80, -0.10),
        ("2026-12-17", "market", 0.90, -0.30),
    ]
    for day, basis, majority, gap in days:
        section = _metrics(0.5, majority, gap, basis)
        section["version_since"] = _SINCE
        section["by_market"] = {"jp": _metrics(0.5, 0.8, 0.05 * (1 if basis else 2), basis)}
        section["four_week"] = _metrics(0.5, majority, gap, basis, n=100)
        section["four_week"]["by_market"] = {"jp": _metrics(0.5, 0.8, 0.0, basis, n=50)}
        section["by_sector"] = {"Tech": _metrics(0.5, majority, gap, basis)}
        section["by_magnitude"] = {"q5": _metrics(0.5, majority, gap, basis)}
        section["by_market_sector"] = {"jp": {"Tech": _metrics(0.5, 0.8, gap, basis)}}
        report = {"date": day, "models": {"production": {"1": section}}}
        (dir_path / f"{day}.json").write_text(json.dumps(report), encoding="utf-8")
    return dir_path


def test_all_rows_moving_average_splits_by_majority_basis(tmp_path):
    df = load_accuracy_trend(str(_write_days(tmp_path)), window=3)
    all_rows = df[df["market"] == "ALL"].reset_index(drop=True)

    assert list(all_rows["majority_basis"]) == ["pooled", "pooled", "market", "market"]
    # 12-16 の平均は 12-14・12-15 の混ぜた数え方の値を入れない
    assert list(all_rows["hit_rate_minus_majority_ma3"]) == pytest.approx(
        [0.10, 0.15, -0.10, -0.20]
    )
    assert list(all_rows["majority_baseline_accuracy_ma3"]) == pytest.approx(
        [0.60, 0.65, 0.80, 0.85]
    )
    # ほかの物差しは印で分けない
    assert list(all_rows["direction_accuracy_ma3"]) == pytest.approx([0.5, 0.5, 0.5, 0.5])


def test_by_market_rows_are_not_split(tmp_path):
    df = load_accuracy_trend(str(_write_days(tmp_path)), window=3)
    jp = df[df["market"] == "jp"].reset_index(drop=True)

    assert list(jp["majority_basis"]) == ["pooled", "pooled", "market", "market"]
    # 1市場の行は数え方で値が変わらないので、今までどおり版の中の直近3行で平均する
    # 12-14・12-15 は 0.10、12-16・12-17 は 0.05
    assert list(jp["hit_rate_minus_majority_ma3"]) == pytest.approx(
        [0.10, 0.10, 0.25 / 3, 0.20 / 3]
    )


def test_column_order_puts_majority_basis_before_version(tmp_path):
    df = load_accuracy_trend(str(_write_days(tmp_path)), window=2)
    columns = list(df.columns)
    i = columns.index("majority_basis")
    assert columns[i - 1 : i + 2] == ["daily_rank_corr_basis", "majority_basis", "version_since"]


def test_four_week_rows_have_majority_basis(tmp_path):
    df = build_four_week_trend(load_accuracy_reports(str(_write_days(tmp_path))))
    all_rows = df[df["market"] == "ALL"]
    assert list(all_rows["majority_basis"]) == ["pooled", "pooled", "market", "market"]
    jp = df[df["market"] == "jp"]
    assert list(jp["majority_basis"]) == ["pooled", "pooled", "market", "market"]
    assert list(df.columns[-3:]) == ["daily_rank_corr_basis", "majority_basis", "version_since"]


@pytest.mark.parametrize("kind", ["sector", "magnitude"])
def test_breakdown_summary_splits_by_majority_basis(tmp_path, kind):
    df = load_breakdown_trend(str(_write_days(tmp_path)), kind=kind)
    assert list(df["majority_basis"]) == ["pooled", "pooled", "market", "market"]

    summary = summarize_breakdown_trend(df, window=5)
    assert len(summary) == 2
    by_basis = {row["majority_basis"]: row for _, row in summary.iterrows()}
    # (-0.10*10 + -0.30*10) / 20 = -0.20。混ぜた数え方の日の 0.10・0.20 は入らない
    assert by_basis["market"]["hit_rate_minus_majority_wavg"] == pytest.approx(-0.20)
    assert by_basis["market"]["n_days"] == 2
    # (0.10*10 + 0.20*10) / 20 = 0.15
    assert by_basis["pooled"]["hit_rate_minus_majority_wavg"] == pytest.approx(0.15)
    assert by_basis["pooled"]["majority_baseline_accuracy_wavg"] == pytest.approx(0.65)


def test_market_sector_summary_is_not_split(tmp_path):
    df = load_breakdown_trend(str(_write_days(tmp_path)), kind="market_sector")
    assert list(df["majority_basis"]) == ["pooled", "pooled", "market", "market"]

    summary = summarize_breakdown_trend(df, window=5)
    assert len(summary) == 1
    row = summary.iloc[0]
    # 1市場の区分は分けない。(0.10 + 0.20 - 0.10 - 0.30) * 10 / 40 = -0.025
    assert row["hit_rate_minus_majority_wavg"] == pytest.approx(-0.025)
    assert row["n_days"] == 4
    # 印の列は直近の日の印を出す
    assert row["majority_basis"] == "market"


def test_breakdown_columns_put_majority_basis_after_magnitude_basis(tmp_path):
    df = load_breakdown_trend(str(_write_days(tmp_path)), kind="sector")
    columns = list(df.columns)
    i = columns.index("magnitude_basis")
    assert columns[i : i + 3] == ["magnitude_basis", "majority_basis", "n_scored"]
    summary = summarize_breakdown_trend(df, window=5)
    columns = list(summary.columns)
    i = columns.index("magnitude_basis")
    assert columns[i : i + 2] == ["magnitude_basis", "majority_basis"]
    assert columns[-1] == "version_since"
