"""unified_model_load へ移した関数が unified_model_pipeline から同じ名前で読めることの確かめ（#3874）。"""

from src.prediction import unified_model_load, unified_model_pipeline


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
