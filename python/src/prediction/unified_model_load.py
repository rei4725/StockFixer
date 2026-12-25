"""
統合モデルの名前の組み方と、保存した統合モデルの読み込み

unified_model_pipeline.py から移した（#3874）。unified_model_pipeline から同じ名前で読める。
"""

import os

from src.utils.data_path_utils import get_models_dir


def make_unified_model_name(model_type: str, horizon: int) -> str:
    """統合モデルの標準命名規則に従いモデル名を返す。

    Args:
        model_type: "XGBoostModel" or "LightGBMModel"
        horizon: 予測ホライズン（営業日）

    Returns:
        例: "UnifiedStockXGB", "UnifiedStockLGB_3d"
    """
    short = model_type.replace("Model", "")
    suffix = f"_{horizon}d" if horizon > 1 else ""
    return f"UnifiedStock{short}{suffix}"


def load_unified_model(model_name: str = "UnifiedStockModel", model_dir: str = None):
    """
    統合モデルをロードする

    Args:
        model_name: モデル名
        model_dir: モデルディレクトリ

    Returns:
        ロードされたモデル
    """
    from src.prediction.manager import ModelManager

    if model_dir is None:
        model_dir = os.path.join(get_models_dir(), "unified")

    mm = ModelManager(model_dir=model_dir)

    # XGBoostかLightGBMかを判定
    xgb_path = os.path.join(model_dir, f"{model_name}.joblib")
    if os.path.exists(xgb_path):
        # モデルタイプを判定するためファイル名から推測
        if "LightGBM" in model_name:
            model = mm.create_model("LightGBMModel", model_name)
        else:
            model = mm.create_model("XGBoostModel", model_name)
        model.load_model(xgb_path)
        return model

    raise FileNotFoundError(f"統合モデルが見つかりません: {xgb_path}")
