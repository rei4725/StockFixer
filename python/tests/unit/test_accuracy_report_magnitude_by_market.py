"""by_magnitude の五分位を市場ごとの順位で切るテスト（#3279）。

jp と us で予想の大きさの水準が違う日に、市場を混ぜて順位を取ると、上の分位ほど片方の市場の
行が多くなり、分位の差が市場の割合の差になる。市場の中の順位で切り、各分位に両方の市場が
それぞれの件数の割合で入るようにする。

各分位の市場の件数を読むため、jp の行はすべて当たり、us の行はすべて外れにする。
分位の的中率がそのまま分位の中の jp の割合になる。
"""

import pandas as pd
import pytest

from src.prediction.accuracy_report import build_horizon_report

MORNING = "20261119_220500"
LABELS = ["q1", "q2", "q3", "q4", "q5"]


def _rows(market: str, preds: list[float], hit: bool) -> pd.DataFrame:
    actuals = [p if hit else -p for p in preds]
    return pd.DataFrame(
        {
            "market": market,
            "symbol": [f"{market}{i}" for i in range(len(preds))],
            "model_name": "production",
            "predicted_at": MORNING,
            "horizon": 1,
            "predicted_ratio": preds,
            "actual_ratio": actuals,
            "direction_match": [hit] * len(preds),
        }
    )


def _mixed(n_jp: int, n_us: int) -> pd.DataFrame:
    # jp の予想は us より2桁大きい。市場を混ぜて順位を取ると上の分位が jp だけになる
    jp = _rows("jp", [0.01 + 0.001 * i for i in range(n_jp)], hit=True)
    us = _rows("us", [0.0001 + 0.00001 * i for i in range(n_us)], hit=False)
    return pd.concat([jp, us], ignore_index=True)


def test_each_quintile_has_both_markets_by_their_share():
    rows = _mixed(20, 40)
    by_mag = build_horizon_report(rows, rows, None)["by_magnitude"]

    assert list(by_mag) == LABELS
    for label in LABELS:
        # jp 4行（20 の5分の1）と us 8行（40 の5分の1）。jp の割合は 4/12
        assert by_mag[label]["n_scored"] == 12, label
        assert by_mag[label]["direction_accuracy"] == pytest.approx(4 / 12), label


def test_report_has_magnitude_basis_marker():
    rows = _mixed(20, 40)
    report = build_horizon_report(rows, rows, None)
    assert report["magnitude_basis"] == "market"


def test_market_with_fewer_than_five_rows_is_left_out():
    # us が4行の日は us を分位に入れず、jp だけで切る
    rows = _mixed(10, 4)
    report = build_horizon_report(rows, rows, None)
    by_mag = report["by_magnitude"]

    assert list(by_mag) == LABELS
    for label in LABELS:
        assert by_mag[label]["n_scored"] == 2, label
        assert by_mag[label]["direction_accuracy"] == pytest.approx(1.0), label
    # 今日の欄と市場の内訳は us の4行も数える
    assert report["n_scored"] == 14
    assert report["by_market"]["us"]["n_scored"] == 4
    assert report["magnitude_basis"] == "market"


def test_empty_when_every_market_has_fewer_than_five_rows():
    rows = _mixed(4, 4)
    report = build_horizon_report(rows, rows, None)
    assert report["by_magnitude"] == {}
    assert report["n_scored"] == 8
    assert report["magnitude_basis"] == "market"


def test_other_sections_do_not_depend_on_the_cut():
    rows = _mixed(20, 40)
    report = build_horizon_report(rows, rows, None)
    assert report["n_scored"] == 60
    assert report["direction_accuracy"] == pytest.approx(20 / 60)
    assert report["by_market"]["jp"]["n_scored"] == 20
    assert report["by_market"]["us"]["n_scored"] == 40
    assert report["four_week"]["n_scored"] == 60
