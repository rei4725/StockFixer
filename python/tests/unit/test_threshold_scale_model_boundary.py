"""閾値の倍率に渡す過去の予想を、今の production の版の境より後の回だけにする（#3906）。

境の前のモデルの予想の振れが混ざると、倍率の分母（前日までの std の中央値）が大きくなり、
閾値が理由なく下がる。8:50 の道と Claude の道が同じアダプタ越しに読むことも確かめる。
"""

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.domain.threshold_scale import threshold_scale_series
from src.infrastructure.persistence.prediction_result_repository import (
    PostgresPredictionResultRepository,
)
from src.prediction.db import save_prediction_accuracy, save_prediction_results
from src.prediction.types import PredictionResult
from src.trading import claude_agent, claude_prediction_tools
from src.trading.execution import runner
from src.trading.execution.params import _attach_threshold_scale, _load_scale_history
from src.utils.db._connection import _db_connection

_CHANGED_AT = "src.prediction.challenger_window.current_production_changed_at"
_JST = timezone(timedelta(hours=9))
_FIRST_RUN = datetime(2026, 9, 1, 22, 46, 31, tzinfo=timezone.utc)
_N_OLD = 50
# 境は最後の古い回と同じ時刻。同じ時刻の回は境の前に数える（ドリフト検査と同じ）
_BOUNDARY = _FIRST_RUN + timedelta(days=_N_OLD - 1)
_TODAY_RATIO = 0.02


def _stamp(day: int) -> str:
    return (_FIRST_RUN + timedelta(days=day)).strftime("%Y%m%d_%H%M%S")


def _ratios(seed: int, n: int, spread: float) -> list[float]:
    return [float(v) for v in np.random.default_rng(seed).normal(0.0, spread, n)]


def _save_history(symbol: str, ratios: list[float], first_day: int) -> None:
    save_prediction_accuracy(
        [
            {
                "market": "jp",
                "symbol": symbol,
                "model_name": "production",
                "predicted_at": _stamp(first_day + i),
                "horizon": 1,
                "predicted_price": 100.0,
                "actual_price": 100.0,
                "predicted_ratio": ratio,
                "actual_ratio": 0.0,
                "direction_match": True,
            }
            for i, ratio in enumerate(ratios)
        ]
    )


def _today(symbol: str, day: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "market": ["jp"],
            "symbol": [symbol],
            "predicted_at": [_stamp(day)],
            "diff_ratio": [_TODAY_RATIO],
        }
    )


def _scale(symbol: str, day: int) -> float:
    history = _load_scale_history(PostgresPredictionResultRepository(), "jp")
    return float(_attach_threshold_scale(_today(symbol, day), history).loc[0, "threshold_scale"])


def _expected(ratios: list[float]) -> float:
    return float(threshold_scale_series(pd.Series(ratios + [_TODAY_RATIO])).iloc[-1])


@pytest.fixture(autouse=True)
def _clean_tables():
    def _clear() -> None:
        with _db_connection() as con:
            con.execute("DELETE FROM prediction_accuracy")
            con.execute("DELETE FROM prediction_results")

    _clear()
    yield
    _clear()


@pytest.mark.parametrize("boundary", [_BOUNDARY, _BOUNDARY.astimezone(_JST)])
def test_scale_uses_only_runs_after_boundary(boundary):
    old, new = _ratios(1, _N_OLD, 0.06), _ratios(2, 19, 0.01)
    _save_history("7203", old, 0)
    _save_history("7203", new, _N_OLD)
    expected = _expected(new)
    # 混ぜた系列の値・1.0・上下限と見分けられる材料であること
    assert expected not in (0.5, 1.0, 2.0)
    assert _expected((old + new)[-60:]) != pytest.approx(expected)

    with patch(_CHANGED_AT, return_value=boundary):
        scale = _scale("7203", _N_OLD + len(new))

    assert scale == pytest.approx(expected)


def test_symbol_with_few_runs_after_boundary_is_neutral():
    old, new = _ratios(1, _N_OLD, 0.06), _ratios(2, 5, 0.01)
    _save_history("7203", old, 0)
    _save_history("7203", new, _N_OLD)
    assert _expected(old + new) != 1.0

    with patch(_CHANGED_AT, return_value=_BOUNDARY):
        scale = _scale("7203", _N_OLD + len(new))

    assert scale == 1.0


def test_no_boundary_reads_latest_60_runs():
    ratios = _ratios(1, _N_OLD, 0.06) + _ratios(2, 19, 0.01)
    _save_history("7203", ratios, 0)

    with patch(_CHANGED_AT, return_value=None):
        history = _load_scale_history(PostgresPredictionResultRepository(), "jp")
        scale = _scale("7203", len(ratios))

    assert list(history["predicted_at"]) == [_stamp(i) for i in range(len(ratios))][-60:]
    assert scale == pytest.approx(_expected(ratios[-60:]))


@patch("src.trading.execution.params.get_optimal_params", return_value={"threshold": 0.01})
@patch("src.trading.claude_prediction_tools._get_held_symbols", return_value=set())
def test_claude_path_reads_same_runs_as_morning_path(_held, _params):
    new = _ratios(2, 19, 0.01)
    _save_history("7203", _ratios(1, _N_OLD, 0.06), 0)
    _save_history("7203", new, _N_OLD)
    save_prediction_results(
        _stamp(_N_OLD + len(new)),
        [PredictionResult("jp", "7203", 1000.0, 1020.0, _TODAY_RATIO, 2)],
    )

    with patch(_CHANGED_AT, return_value=_BOUNDARY):
        result = claude_prediction_tools._handle_get_predictions(
            "jp", MagicMock(), PostgresPredictionResultRepository()
        )

    assert result["threshold_scale"] == pytest.approx(_expected(new))
    for module in (runner, claude_agent, claude_prediction_tools):
        assert module._load_scale_history is _load_scale_history
