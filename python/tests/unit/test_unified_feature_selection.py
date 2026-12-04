"""統合モデルの特徴量選択（unified_feature_selection）の除外の数・順位・同点の並べ方・保存の引数を留める（#2544）。"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import src.prediction.unified_feature_selection as ufs


def _setup(monkeypatch, importances_mean, importances_std=None, min_features=3, drop_ratio=0.3):
    saved = []
    perm_calls = []

    def fake_permutation_importance(estimator, X, y, **kwargs):
        perm_calls.append((estimator, X, y, kwargs))
        std = importances_std if importances_std is not None else [0.0] * len(importances_mean)
        return SimpleNamespace(
            importances_mean=np.asarray(importances_mean, dtype=float),
            importances_std=np.asarray(std, dtype=float),
        )

    def fake_save(model_type, market, model_name, run_id, df):
        saved.append(
            {
                "model_type": model_type,
                "market": market,
                "model_name": model_name,
                "run_id": run_id,
                "df": df.copy(),
            }
        )

    monkeypatch.setattr(ufs, "permutation_importance", fake_permutation_importance)
    monkeypatch.setattr(ufs, "save_feature_selection", fake_save)
    monkeypatch.setattr(ufs, "FEATURE_SELECTION_MIN_FEATURES", min_features)
    monkeypatch.setattr(ufs, "FEATURE_SELECTION_DROP_RATIO", drop_ratio)
    return saved, perm_calls


def _frame(columns, rows=10):
    data = {c: np.arange(rows, dtype=float) + i for i, c in enumerate(columns)}
    X = pd.DataFrame(data)
    y = pd.Series(np.arange(rows, dtype=float))
    return X, y


def _model():
    return SimpleNamespace(model=object(), model_name="unified_xgb")


@pytest.mark.parametrize("columns", [[], ["a"], ["a", "b", "c"]])
def test_no_save_when_empty_or_columns_at_most_min(monkeypatch, columns):
    saved, perm_calls = _setup(monkeypatch, [0.1] * len(columns), min_features=3)
    if columns:
        X, y = _frame(columns)
    else:
        X, y = pd.DataFrame(), pd.Series(dtype=float)
    ufs._compute_and_save_unified_feature_selection(_model(), X, y)
    assert saved == []
    assert perm_calls == []


def test_exclusion_count_rank_and_tie_order(monkeypatch):
    # n=7, MIN=3, ratio=0.3 -> min(int(2.1), 7-3) = min(2, 4) = 2 件を除外
    columns = ["f_e", "f_b", "f_a", "f_d", "f_c", "f_g", "f_f"]
    means = [0.5, 0.2, 0.2, 0.9, 0.1, 0.1, 0.3]
    stds = [0.05, 0.02, 0.01, 0.09, 0.03, 0.04, 0.06]
    saved, _ = _setup(monkeypatch, means, stds, min_features=3, drop_ratio=0.3)
    X, y = _frame(columns)

    ufs._compute_and_save_unified_feature_selection(_model(), X, y)

    assert len(saved) == 1
    df = saved[0]["df"]
    # 重要度の降順、同点（0.2 の f_a/f_b、0.1 の f_c/f_g）は名前の昇順
    assert df["feature"].tolist() == ["f_d", "f_e", "f_f", "f_a", "f_b", "f_c", "f_g"]
    assert df["importance_mean"].tolist() == [0.9, 0.5, 0.3, 0.2, 0.2, 0.1, 0.1]
    assert df["importance_std"].tolist() == [0.09, 0.05, 0.06, 0.01, 0.02, 0.03, 0.04]
    assert df["importance_rank"].tolist() == [1, 2, 3, 4, 5, 6, 7]
    assert df["is_excluded"].tolist() == [False, False, False, False, False, True, True]


def test_exclusion_count_capped_by_min_features(monkeypatch):
    # n=5, MIN=4, ratio=0.5 -> min(int(2.5), 5-4) = min(2, 1) = 1 件だけ除外
    columns = ["a", "b", "c", "d", "e"]
    means = [0.4, 0.3, 0.2, 0.1, 0.5]
    saved, _ = _setup(monkeypatch, means, min_features=4, drop_ratio=0.5)
    X, y = _frame(columns)

    ufs._compute_and_save_unified_feature_selection(_model(), X, y)

    df = saved[0]["df"]
    assert df["feature"].tolist() == ["e", "a", "b", "c", "d"]
    assert df["importance_rank"].tolist() == [1, 2, 3, 4, 5]
    assert df.loc[df["is_excluded"], "feature"].tolist() == ["d"]


def test_exclusion_count_zero_when_ratio_rounds_down(monkeypatch):
    # n=4, MIN=3, ratio=0.2 -> min(int(0.8), 1) = 0 件で、何も除外しない
    saved, _ = _setup(monkeypatch, [0.4, 0.3, 0.2, 0.1], min_features=3, drop_ratio=0.2)
    X, y = _frame(["a", "b", "c", "d"])

    ufs._compute_and_save_unified_feature_selection(_model(), X, y)

    df = saved[0]["df"]
    assert not df["is_excluded"].any()


def test_save_arguments_and_protected_by_shap_false(monkeypatch):
    saved, _ = _setup(monkeypatch, [0.4, 0.3, 0.2, 0.1], min_features=3, drop_ratio=0.3)
    X, y = _frame(["a", "b", "c", "d"])

    ufs._compute_and_save_unified_feature_selection(_model(), X, y)

    assert len(saved) == 1
    call = saved[0]
    assert call["model_type"] == "unified"
    assert call["market"] == "all"
    assert call["model_name"] == "unified_xgb"
    assert call["df"]["protected_by_shap"].tolist() == [False, False, False, False]
