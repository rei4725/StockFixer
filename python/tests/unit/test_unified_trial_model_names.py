"""is_trial_model を本番の名前の一覧と照らす、学習をしない純なテスト（#2951）。

test_unified_trial_model_early_stop.py は実際に学習させるため、
pytest-xdist の並列の回（CI の -n 2）では飛ぶ。ここは学習をしないので並列でも動く。
challenger と夜間の候補の名前が末尾を変えると、early stopping に戻って
定数の予想を学ぶ事故（#1774）になるので、その名前の一覧で枝を確かめる。
"""

import pytest

from src.prediction.backtest_promotion.state import CANDIDATE_NAMES
from src.prediction.shadow_evaluation import (
    _UNIFIED_CHALLENGER_NAMES,
    _UNIFIED_PRODUCTION_NAMES,
)
from src.prediction.unified_model_pipeline import make_unified_model_name
from src.prediction.unified_split import is_trial_model


def test_name_lists_are_not_empty():
    assert len(_UNIFIED_CHALLENGER_NAMES) == 3
    assert len(CANDIDATE_NAMES) == 2
    assert len(_UNIFIED_PRODUCTION_NAMES) == 3


@pytest.mark.parametrize("name", list(_UNIFIED_CHALLENGER_NAMES) + list(CANDIDATE_NAMES))
def test_challenger_and_candidate_names_are_trial(name):
    assert is_trial_model(name) is True


@pytest.mark.parametrize("name", list(_UNIFIED_PRODUCTION_NAMES))
def test_production_names_are_not_trial(name):
    assert is_trial_model(name) is False


@pytest.mark.parametrize("model_type", ["XGBoostModel", "LightGBMModel"])
@pytest.mark.parametrize("horizon", [1, 3])
def test_made_unified_model_names_are_not_trial(model_type, horizon):
    assert is_trial_model(make_unified_model_name(model_type, horizon)) is False


@pytest.mark.parametrize(
    "name",
    [
        "UnifiedStockXGBoost_challenger_old",
        "UnifiedStockLightGBM_candidate_v2",
        "challenger_UnifiedStockXGBoost",
    ],
)
def test_word_not_at_end_is_not_trial(name):
    assert is_trial_model(name) is False
