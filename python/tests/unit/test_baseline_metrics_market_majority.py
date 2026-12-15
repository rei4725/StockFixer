"""多数派の基準を市場ごとに数えるテスト（#3387）。

jp と us の上げ下げの向きが逆の日に、混ぜた上げ率から1つの多数派を出すと、
どの市場でも基準に負けている予想が全体では基準を上回って見える。
"""

import pandas as pd
import pytest

from src.prediction.baseline_metrics import baseline_metrics


def _market_rows(market: str, pred: list, actual: list) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "market": market,
            "symbol": [f"{market}{i}" for i in range(len(pred))],
            "predicted_ratio": pred,
            "actual_ratio": actual,
        }
    )


# jp は10行で上げ8（上げ率 0.8）。上げの7行と下げの2行を「上がる」と言い、的中 7/10
_JP_ACTUAL = [0.01] * 8 + [-0.01] * 2
_JP_PRED = [0.02] * 7 + [-0.02] + [0.02] * 2
# us は10行で上げ3（上げ率 0.3）。上げの3行と下げの1行を「上がる」と言わず、的中 6/10
_US_ACTUAL = [0.01] * 3 + [-0.01] * 7
_US_PRED = [-0.02] * 3 + [0.02] + [-0.02] * 6


def _opposite_markets() -> pd.DataFrame:
    return pd.concat(
        [_market_rows("jp", _JP_PRED, _JP_ACTUAL), _market_rows("us", _US_PRED, _US_ACTUAL)],
        ignore_index=True,
    )


def test_majority_is_weighted_by_market_when_directions_split():
    rows = _opposite_markets()
    m = baseline_metrics(rows)

    # 市場ごとの多い方の的中の件数は jp 8・us 7、全体の 20 行で割る
    assert m["majority_baseline_accuracy"] == pytest.approx((8 + 7) / 20)
    # 混ぜた上げ率 11/20 から出した 0.55 ではない
    assert m["majority_baseline_accuracy"] != pytest.approx(0.55)
    assert m["hit_rate_minus_majority"] == pytest.approx(13 / 20 - 15 / 20)
    assert m["majority_basis"] == "market"
    # 上げ率と的中率は混ぜたまま
    assert m["actual_up_rate"] == pytest.approx(11 / 20)
    assert m["hit_rate_minus_up_rate"] == pytest.approx(13 / 20 - 11 / 20)


def test_total_edge_is_not_positive_when_every_market_is_negative():
    rows = _opposite_markets()
    per_market = [baseline_metrics(rows[rows["market"] == mk]) for mk in ("jp", "us")]
    assert all(pm["hit_rate_minus_majority"] < 0 for pm in per_market)

    assert baseline_metrics(rows)["hit_rate_minus_majority"] <= 0


def test_one_market_keeps_the_pooled_value():
    rows = _market_rows("jp", _JP_PRED, _JP_ACTUAL)
    with_market = baseline_metrics(rows)
    without_market = baseline_metrics(rows.drop(columns=["market"]))

    assert with_market["majority_baseline_accuracy"] == pytest.approx(0.8)
    for key in ("majority_baseline_accuracy", "hit_rate_minus_majority"):
        assert with_market[key] == without_market[key]


def test_rows_without_market_are_marked_pooled():
    rows = _opposite_markets().drop(columns=["market"])
    m = baseline_metrics(rows)

    assert m["majority_baseline_accuracy"] == pytest.approx(0.55)
    assert m["majority_basis"] == "pooled"


def test_dropped_rows_are_not_counted_in_market_majority():
    rows = _opposite_markets()
    rows.loc[0, "actual_ratio"] = None
    m = baseline_metrics(rows)

    # jp は9行で上げ7・下げ2、us は10行で下げ7
    assert m["n_baseline"] == 19
    assert m["majority_baseline_accuracy"] == pytest.approx((7 + 7) / 19)
