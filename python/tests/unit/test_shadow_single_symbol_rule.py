"""影の比べの銘柄1つの分かれ道のテスト（#2734）。

どの表も (market, symbol) が1つ以下なら、銘柄の間の順位相関を測れないので
SINGLE_SYMBOL_WIN_RULE（Hit Rate と Sharpe の両方が上回る。等しいと勝たない）で決める。
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.prediction.shadow_metrics import _single_symbol

# 銘柄1つの実際の変化率。日の列は持たせない（銘柄1つの日ごとの標準偏差は測れないため）
_ACTUAL = np.array([0.01, -0.02, 0.03, -0.01, 0.02, 0.015])


def _keys(pairs: list[tuple[str, str]]) -> pd.DataFrame:
    return pd.DataFrame(
        {"market": [m for m, _ in pairs], "symbol": [s for _, s in pairs], "x": range(len(pairs))}
    )


class TestSingleSymbol:
    def test_two_tables_of_one_symbol_are_single(self):
        a = _keys([("us", "AAPL"), ("us", "AAPL")])
        b = _keys([("us", "AAPL")])
        assert _single_symbol(a, b) is True

    def test_table_with_two_symbols_is_not_single(self):
        a = _keys([("us", "AAPL"), ("us", "MSFT")])
        b = _keys([("us", "AAPL")])
        assert _single_symbol(a, b) is False

    def test_same_symbol_in_two_markets_is_not_single(self):
        a = _keys([("us", "AAPL"), ("jp", "AAPL")])
        b = _keys([("us", "AAPL")])
        assert _single_symbol(a, b) is False

    def test_empty_table_is_skipped(self):
        assert _single_symbol(pd.DataFrame(), _keys([("us", "AAPL")])) is True
        assert _single_symbol(_keys([("us", "AAPL")]), pd.DataFrame()) is True

    def test_table_without_market_and_symbol_columns_is_not_single(self):
        no_keys = pd.DataFrame({"predicted_ratio": [0.01, 0.02]})
        assert _single_symbol(no_keys, _keys([("us", "AAPL")])) is False


def _table(model_name: str, predicted: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "market": "us",
            "symbol": "AAPL",
            "model_name": model_name,
            "predicted_ratio": predicted,
            "actual_ratio": _ACTUAL,
        }
    )
    df["direction_match"] = ((df["predicted_ratio"] >= 0) == (df["actual_ratio"] >= 0)).astype(int)
    return df


def _evaluate_shadow(tables: dict[str, pd.DataFrame]) -> dict:
    from src.prediction.shadow_evaluation import evaluate_shadow_models

    with (
        patch(
            "src.prediction.shadow_evaluation.load_prediction_accuracy",
            side_effect=lambda **kw: tables[kw["model_name"]],
        ),
        patch("src.prediction.shadow_evaluation._record_ab_result"),
    ):
        return evaluate_shadow_models(production_version="production", challenger_version="chal")


def _predict_with_misses(*misses: int) -> np.ndarray:
    """misses の行だけ向きを外し、ほかは実際の向きに合わせた予想（値は行ごとに違う）。"""
    predicted = _ACTUAL * 0.5 + np.sign(_ACTUAL) * 0.001 * np.arange(1, len(_ACTUAL) + 1)
    for i in misses:
        predicted[i] = -predicted[i]
    return predicted


class TestSingleSymbolWinRule:
    def test_single_symbol_uses_single_symbol_win_rule(self):
        from src.prediction.shadow_evaluation import SINGLE_SYMBOL_WIN_RULE

        tables = {
            "production": _table("production", _predict_with_misses(2)),
            "chal": _table("chal", _predict_with_misses(0)),
        }
        assert _evaluate_shadow(tables)["win_rule"] == SINGLE_SYMBOL_WIN_RULE

    def test_challenger_wins_when_hit_rate_and_sharpe_both_better(self):
        # production は2行外し、challenger は1行も外さない
        tables = {
            "production": _table("production", _predict_with_misses(2, 4)),
            "chal": _table("chal", _predict_with_misses()),
        }
        result = _evaluate_shadow(tables)

        assert result["challenger_hit_rate"] > result["production_hit_rate"]
        assert result["challenger_sharpe"] > result["production_sharpe"]
        assert result["challenger_constant"] is False
        assert result["challenger_wins"] is True

    def test_equal_hit_rate_does_not_win_even_if_sharpe_better(self):
        # どちらも1行だけ外す。production は大きく動いた行（0.03）を、challenger は小さい行を外す
        tables = {
            "production": _table("production", _predict_with_misses(2)),
            "chal": _table("chal", _predict_with_misses(0)),
        }
        from src.prediction.shadow_evaluation import SINGLE_SYMBOL_WIN_RULE

        result = _evaluate_shadow(tables)

        assert result["win_rule"] == SINGLE_SYMBOL_WIN_RULE
        assert result["challenger_hit_rate"] == pytest.approx(result["production_hit_rate"])
        assert result["challenger_sharpe"] > result["production_sharpe"]
        assert result["challenger_wins"] is False
