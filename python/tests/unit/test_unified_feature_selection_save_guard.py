"""統合モデルの学習で、特徴量選択の記録の失敗がモデルの保存を止めないことを留める（#2646）。"""

import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

import src.prediction.manager as manager
import src.prediction.unified_feature_selection as ufs
import src.prediction.unified_model_pipeline as ump


def _setup(monkeypatch, save_side_effect=None):
    n = 20
    raw_df = pd.DataFrame(
        {
            "close_lag1": [float(i) for i in range(100, 100 + n)],
            "y": [0.01] * n,
            "market": ["jp"] * n,
            "symbol": ["7203"] * n,
        }
    )
    X = pd.DataFrame(
        {
            "close_lag1": [float(i) for i in range(100, 100 + n)],
            "rsi": [float(i % 7) for i in range(n)],
        }
    )
    y = pd.Series([0.01] * n)
    monkeypatch.setattr(ump, "load_all_stock_data", lambda: raw_df)
    monkeypatch.setattr(ump, "prepare_unified_features", lambda df, **k: (X, y))

    model = MagicMock()
    model.model_name = "TestUnifiedModel"
    mm = MagicMock()
    mm.create_model.return_value = model
    monkeypatch.setattr(manager, "ModelManager", lambda model_dir=None: mm)

    def fake_permutation_importance(estimator, X_eval, y_eval, **kwargs):
        cols = len(X_eval.columns)
        return SimpleNamespace(
            importances_mean=np.linspace(0.1, 0.0, cols),
            importances_std=np.zeros(cols),
        )

    save_calls = []

    def fake_save(*args, **kwargs):
        save_calls.append(args)
        if save_side_effect is not None:
            raise save_side_effect

    monkeypatch.setattr(ufs, "permutation_importance", fake_permutation_importance)
    monkeypatch.setattr(ufs, "save_feature_selection", fake_save)
    monkeypatch.setattr(ufs, "FEATURE_SELECTION_MIN_FEATURES", 0)

    error_logs = []
    fake_logger = MagicMock()
    fake_logger.error.side_effect = lambda msg, *a, **k: error_logs.append((msg, k))
    monkeypatch.setattr(ump, "logger", fake_logger)
    return model, save_calls, error_logs


def test_model_saved_when_save_feature_selection_raises(monkeypatch, tmp_path):
    model, save_calls, error_logs = _setup(monkeypatch, RuntimeError("db down"))

    ump.train_unified_model(model_name="TestUnifiedModel", save_dir=str(tmp_path))

    assert len(save_calls) == 1
    model.save_model.assert_called_once_with(os.path.join(str(tmp_path), "TestUnifiedModel.joblib"))
    assert len(error_logs) == 1
    assert error_logs[0][1].get("exc_info") is True


def test_model_saved_when_permutation_importance_raises(monkeypatch, tmp_path):
    model, save_calls, error_logs = _setup(monkeypatch)

    def boom(*a, **k):
        raise ValueError("bad estimator")

    monkeypatch.setattr(ufs, "permutation_importance", boom)

    ump.train_unified_model(model_name="TestUnifiedModel", save_dir=str(tmp_path))

    assert save_calls == []
    model.save_model.assert_called_once()
    assert len(error_logs) == 1


def test_no_error_log_when_selection_succeeds(monkeypatch, tmp_path):
    model, save_calls, error_logs = _setup(monkeypatch)

    ump.train_unified_model(model_name="TestUnifiedModel", save_dir=str(tmp_path))

    assert len(save_calls) == 1
    model.save_model.assert_called_once()
    assert error_logs == []


def test_save_selection_false_does_not_compute(monkeypatch, tmp_path):
    model, save_calls, error_logs = _setup(monkeypatch, RuntimeError("db down"))

    ump.train_unified_model(
        model_name="TestUnifiedModel", save_dir=str(tmp_path), save_selection=False
    )

    assert save_calls == []
    model.save_model.assert_called_once()
    assert error_logs == []


def test_train_failure_still_raises(monkeypatch, tmp_path):
    model, save_calls, _ = _setup(monkeypatch)
    model.train.side_effect = RuntimeError("fit failed")

    with pytest.raises(RuntimeError, match="fit failed"):
        ump.train_unified_model(model_name="TestUnifiedModel", save_dir=str(tmp_path))

    assert save_calls == []
    model.save_model.assert_not_called()


def test_model_save_failure_still_raises(monkeypatch, tmp_path):
    model, _, _ = _setup(monkeypatch)
    model.save_model.side_effect = OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        ump.train_unified_model(model_name="TestUnifiedModel", save_dir=str(tmp_path))
