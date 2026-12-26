"""unified_model_load の確かめ。

- 移した関数が unified_model_pipeline から同じ名前で読めること（#3874）
- 本物の小さなモデルを保存し、load_unified_model で読み戻せること（#3884）
"""

import importlib
import sys

import numpy as np
import pandas as pd
import pytest

from src.prediction import manager, unified_model_load, unified_model_pipeline

_FEATURES = ["Close_lag1", "feature_a", "feature_b"]
_N_SAMPLES = 60


def test_load_unified_model_is_reexported_from_pipeline():
    assert unified_model_pipeline.load_unified_model is unified_model_load.load_unified_model


def test_make_unified_model_name_is_reexported_from_pipeline():
    assert (
        unified_model_pipeline.make_unified_model_name is unified_model_load.make_unified_model_name
    )


def test_make_unified_model_name_keeps_naming():
    assert unified_model_load.make_unified_model_name("XGBoostModel", 1) == "UnifiedStockXGBoost"
    assert (
        unified_model_load.make_unified_model_name("LightGBMModel", 3) == "UnifiedStockLightGBM_3d"
    )


@pytest.fixture(scope="module")
def features() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame({name: rng.normal(size=_N_SAMPLES) for name in _FEATURES})


@pytest.fixture(scope="module")
def model_classes():
    """本物のモデルのクラス。このファイルの間、ModelManager にもこれを使わせる。

    test_model_manager は収集の時に sys.modules のモデルのモジュールを MagicMock に
    差し替える。その後に集めても本物で確かめるよう、読み直して差し込む。
    """
    with pytest.MonkeyPatch.context() as mp:
        classes = {}
        for module, class_name in (("xgboost", "XGBoostModel"), ("lightgbm", "LightGBMModel")):
            full_name = f"src.prediction.models.{module}"
            mp.delitem(sys.modules, full_name, raising=False)
            classes[class_name] = getattr(importlib.import_module(full_name), class_name)
            mp.setattr(manager, class_name, classes[class_name])
        yield classes


@pytest.fixture(scope="module")
def trained_models(features, model_classes):
    """学習済みの小さな本物のモデル。種類の名前から引く。"""
    # 目的変数を小さくすると、既定の reg_alpha で木が割れず予測が一定になる
    y = features["Close_lag1"]
    # n_jobs=1: xdist の並列でネイティブ拡張のスレッドが競合しないようにする（#615）
    models = {
        "XGBoostModel": model_classes["XGBoostModel"](n_estimators=5, max_depth=2, n_jobs=1),
        "LightGBMModel": model_classes["LightGBMModel"](
            n_estimators=5, num_leaves=3, min_child_samples=5, n_jobs=1
        ),
    }
    for model in models.values():
        model.train(features, y)
        # 予測が全部同じ値だと、読み戻しの一致を見ても取り違えに気づけない
        assert model.predict(features).nunique() > 1
    return models


@pytest.fixture(autouse=True)
def models_root(tmp_path, monkeypatch):
    """既定の置き場を tmp_path の下に差し替える（本物のモデルの置き場を読まない）。"""
    root = tmp_path / "models_root"
    monkeypatch.setattr(unified_model_load, "get_models_dir", lambda: str(root))
    return root


@pytest.mark.parametrize("suffix", ["", "_challenger", "_20261001_223000"])
@pytest.mark.parametrize(
    ("base_name", "class_name"),
    [("UnifiedStockXGBoost", "XGBoostModel"), ("UnifiedStockLightGBM", "LightGBMModel")],
)
def test_load_restores_type_name_and_predictions(
    tmp_path, features, model_classes, trained_models, base_name, class_name, suffix
):
    model_name = base_name + suffix
    saved = trained_models[class_name]
    saved.save_model(str(tmp_path / f"{model_name}.joblib"))

    loaded = unified_model_load.load_unified_model(model_name, model_dir=str(tmp_path))

    assert type(loaded) is model_classes[class_name]
    assert loaded.model_name == model_name
    pd.testing.assert_series_equal(
        loaded.predict(features), saved.predict(features), check_exact=True
    )


def test_load_reads_unified_under_models_dir_by_default(models_root, features, trained_models):
    unified_dir = models_root / "unified"
    unified_dir.mkdir(parents=True)
    saved = trained_models["XGBoostModel"]
    saved.save_model(str(unified_dir / "UnifiedStockXGBoost.joblib"))

    loaded = unified_model_load.load_unified_model("UnifiedStockXGBoost")

    pd.testing.assert_series_equal(
        loaded.predict(features), saved.predict(features), check_exact=True
    )


@pytest.mark.parametrize("damage", ["garbage", "empty", "truncated"])
def test_broken_file_is_not_reported_as_missing(tmp_path, trained_models, damage):
    """get_cached_model は FileNotFoundError だけを「モデルが無い」と読む。"""
    path = tmp_path / "UnifiedStockXGBoost.joblib"
    trained_models["XGBoostModel"].save_model(str(path))
    whole = path.read_bytes()
    broken = {
        "garbage": b"not a joblib file",
        "empty": b"",
        "truncated": whole[: len(whole) // 2],
    }
    path.write_bytes(broken[damage])

    with pytest.raises(Exception) as excinfo:
        unified_model_load.load_unified_model("UnifiedStockXGBoost", model_dir=str(tmp_path))

    assert not isinstance(excinfo.value, FileNotFoundError)
