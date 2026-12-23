"""8:50 の閾値の倍率を、銘柄ごとの直近の h1 の予想の系列から作る（#3854、親 #1848）。

バックテストの make_signal と同じ domain の式（threshold_scale_series）を使い、
同じ予想の系列に同じ倍率を返すことを確かめる。
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.backtest.task import ReturnRegressionTask
from src.domain.ports import PredictionResultRepository
from src.domain.threshold_scale import latest_threshold_scale, threshold_scale_series
from src.trading.execution.params import (
    _attach_dynamic_thresholds,
    _attach_threshold_scale,
    _load_scale_history,
    threshold_scale_summary,
)

_BASE = 0.01


def _series(seed: int, n: int = 40, spread: float = 0.01) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(0.0, spread, n))


def _history(symbol: str, pred: pd.Series) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "symbol": symbol,
            "predicted_at": [f"202612{i:02d}_225000" for i in range(len(pred))],
            "diff_ratio": pred.to_numpy(),
        }
    )


def _today(rows: list[tuple[str, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "market": "jp",
            "symbol": [s for s, _ in rows],
            "predicted_at": "20261299_225000",
            "diff_ratio": [d for _, d in rows],
        }
    )


@patch("src.trading.execution.params.get_optimal_params", return_value={"threshold": _BASE})
def test_scale_matches_backtest_make_signal(_params):
    pred = _series(1)
    # 最後の日を大きく動かし、倍率が 1.0 でも下限でもない値にする
    pred.iloc[-1] = 0.03
    history = _history("7203", pred.iloc[:-1])
    today = _today([("7203", float(pred.iloc[-1]))])

    enriched = _attach_dynamic_thresholds(_attach_threshold_scale(today, history))

    expected_scale = float(threshold_scale_series(pred).iloc[-1])
    assert expected_scale not in (0.5, 1.0)
    assert enriched.loc[0, "threshold_scale"] == pytest.approx(expected_scale)
    assert enriched.loc[0, "threshold_scale"] == pytest.approx(latest_threshold_scale(pred))
    assert enriched.loc[0, "effective_buy_threshold"] == pytest.approx(_BASE * expected_scale)
    signal = ReturnRegressionTask(threshold=_BASE).make_signal(pred)
    buys = pred.iloc[-1] > enriched.loc[0, "effective_buy_threshold"]
    assert int(signal.iloc[-1]) == (1 if buys else 0)


@patch("src.trading.execution.params.get_optimal_params", return_value={"threshold": _BASE})
def test_crowded_day_does_not_halve_threshold(_params):
    # 全銘柄の今日の予想が同じ向き・ほぼ同じ大きさ（横断の変動係数は 0 に近い）
    symbols = [f"{7200 + i}" for i in range(10)]
    history = pd.concat([_history(s, _series(i, n=39)) for i, s in enumerate(symbols)])
    today = _today([(s, 0.010 + i * 1e-5) for i, s in enumerate(symbols)])

    enriched = _attach_dynamic_thresholds(_attach_threshold_scale(today, history))

    assert (enriched["threshold_scale"] > 0.5).all()
    assert (enriched["effective_buy_threshold"] > _BASE * 0.5).all()
    for i, s in enumerate(symbols):
        full = pd.concat([_series(i, n=39), pd.Series([0.010 + i * 1e-5])], ignore_index=True)
        row = enriched[enriched["symbol"] == s].iloc[0]
        assert row["threshold_scale"] == pytest.approx(latest_threshold_scale(full))


def test_short_history_symbol_gets_neutral_scale():
    history = pd.concat([_history("7203", _series(1, n=39)), _history("9984", _series(2, n=3))])
    today = _today([("7203", 0.02), ("9984", 0.02), ("6758", 0.02)])

    out = _attach_threshold_scale(today, history)

    scales = dict(zip(out["symbol"], out["threshold_scale"]))
    assert scales["9984"] == 1.0
    assert scales["6758"] == 1.0
    assert scales["7203"] != 1.0


def test_unreadable_history_gives_neutral_scale_and_does_not_raise():
    repo = MagicMock(spec=PredictionResultRepository)
    repo.recent_h1_ratios.side_effect = RuntimeError("db down")

    history = _load_scale_history(repo, "jp")
    out = _attach_threshold_scale(_today([("7203", 0.02), ("9984", -0.01)]), history)

    assert history.empty
    assert list(out["threshold_scale"]) == [1.0, 1.0]


def test_broken_history_columns_give_neutral_scale():
    out = _attach_threshold_scale(_today([("7203", 0.02)]), pd.DataFrame({"x": [1]}))
    assert list(out["threshold_scale"]) == [1.0]


def test_port_default_history_is_empty():
    class _Repo(PredictionResultRepository):
        def latest_timestamp(self, model_version=None):
            return None

        def results_at(self, predicted_at=None, market=None, top_n=None, worst_n=None):
            return pd.DataFrame()

        def markets_at(self, predicted_at=None):
            return []

        def get_latest_by_market(self, market):
            return pd.DataFrame()

    assert _Repo().recent_h1_ratios("jp").empty


def test_without_scale_column_threshold_is_base():
    with patch(
        "src.trading.execution.params.get_optimal_params", return_value={"threshold": _BASE}
    ):
        enriched = _attach_dynamic_thresholds(_today([("7203", 0.02)]))
    assert enriched.loc[0, "threshold_scale"] == 1.0
    assert enriched.loc[0, "effective_buy_threshold"] == pytest.approx(_BASE)


@patch("src.trading.execution.params.get_optimal_params", return_value={"threshold": _BASE})
@patch("src.trading.claude_prediction_tools._get_held_symbols", return_value=set())
def test_claude_path_uses_same_history(_held, _params):
    from src.trading.claude_prediction_tools import _handle_get_predictions

    pred = _series(1)
    pred.iloc[-1] = 0.03
    today = _today([("7203", float(pred.iloc[-1]))]).assign(
        current_price=1000.0, confidence_ratio=1.0
    )
    repo = MagicMock(spec=PredictionResultRepository)
    repo.get_latest_by_market.return_value = today
    repo.recent_h1_ratios.return_value = _history("7203", pred.iloc[:-1])

    result = _handle_get_predictions("jp", MagicMock(), repo)

    repo.recent_h1_ratios.assert_called_once()
    assert result["threshold_scale"] == pytest.approx(latest_threshold_scale(pred))


def test_summary_is_median_of_symbol_scales():
    frame = pd.DataFrame({"threshold_scale": [0.5, 1.0, 2.0, 1.2]})
    assert threshold_scale_summary(frame) == pytest.approx(1.1)
    assert threshold_scale_summary(pd.DataFrame()) == 1.0
