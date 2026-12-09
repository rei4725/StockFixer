"""残りの市場の番号の表も domain/market_codes.py から読まれているか（#2923）"""

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.domain.market_codes import MARKET_CODES
from src.prediction import predict_single, shap_explain, training_record, unified_model_pipeline
from src.prediction.training_record import _market_name
from src.prediction.unified_model_pipeline import (
    _load_all_ohlcv_for_unified,
    prepare_unified_features,
)


def test_modules_read_the_domain_table() -> None:
    # 同じ値を手で持つのではなく、表そのものを読む
    assert unified_model_pipeline.MARKET_CODES is MARKET_CODES
    assert predict_single.MARKET_CODES is MARKET_CODES
    assert shap_explain.MARKET_CODES is MARKET_CODES


def test_reverse_table_is_built_from_domain_table() -> None:
    assert training_record.MARKET_CODES is MARKET_CODES
    assert training_record._MARKET_NAMES == {code: name for name, code in MARKET_CODES.items()}
    assert training_record._MARKET_NAMES == {0: "us", 1: "jp"}


@pytest.mark.parametrize(
    "code, expected",
    [(0, "us"), (1, "jp"), (0.0, "us"), (1.0, "jp"), (-1, "code_-1"), (2.5, "code_2.5")],
)
def test_market_name_values_unchanged(code: float, expected: str) -> None:
    assert _market_name(code) == expected


def test_prepare_unified_features_fills_market_encoded() -> None:
    df = pd.DataFrame(
        {
            "market": ["us", "jp", "xx"],
            "symbol": ["A", "B", "C"],
            "close": [1.0, 2.0, 3.0],
            "y": [0.1, 0.2, 0.3],
        }
    )
    X, _ = prepare_unified_features(df, apply_saved_exclusions=False)
    assert X["market_encoded"].tolist() == [0, 1, -1]


def test_prepare_unified_features_keeps_existing_market_encoded() -> None:
    df = pd.DataFrame(
        {
            "market": ["us"],
            "symbol": ["A"],
            "close": [1.0],
            "market_encoded": [1],
            "y": [0.1],
        }
    )
    X, _ = prepare_unified_features(df, apply_saved_exclusions=False)
    assert X["market_encoded"].tolist() == [1]


def test_multi_horizon_path_fills_market_encoded() -> None:
    idx = pd.date_range("2024-01-01", periods=2)

    def _lag(df_feat, target_horizon):
        return pd.DataFrame({"close": [1.0, 2.0]}, index=idx), pd.Series([0.1, 0.2], index=idx)

    port = MagicMock()
    port.add_technical_indicators.side_effect = lambda raw: raw
    port.create_basic_lag_features.side_effect = _lag
    raw = pd.DataFrame({"Close": [1.0, 2.0]}, index=idx)
    symbols = [("us", "A"), ("jp", "B"), ("xx", "C")]
    with (
        patch.object(unified_model_pipeline, "get_market_data_port", return_value=port),
        patch("src.utils.db.load_all_raw_ohlcv_symbols", return_value=symbols),
        patch("src.utils.db.load_raw_ohlcv", return_value=raw),
        patch.object(unified_model_pipeline, "_raise_if_order_market_mostly_dropped"),
    ):
        X, _ = _load_all_ohlcv_for_unified(3)
    assert X["market_encoded"].tolist() == [0, 0, 1, 1, -1, -1]
