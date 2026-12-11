"""外れの日の行に統合モデルを当てて SHAP の寄与を出す（#2934）。

shap_values には銘柄別モデルの行しか書かれず、本番の予想を出す統合モデル
（UnifiedStockXGBoost など）の行は無い。外れ原因分析はこの関数で、外れの日の
特徴量の行に統合モデルを当てた寄与をその場で出す。予想の値を作る道からは
呼ばれない。
"""

from typing import Optional

import pandas as pd

from src.domain.market_codes import MARKET_CODES
from src.prediction.unified_ensemble import resolve_expected_features
from src.prediction.unified_model_pipeline import load_unified_model
from src.utils.data_path_utils import normalize_col
from src.utils.logger import get_logger

logger = get_logger(__name__)


def is_unified_model_name(model_name: str) -> bool:
    """統合モデルの名か（UnifiedStock で始まる）。"""
    return model_name.startswith("UnifiedStock")


def compute_unified_miss_shap(
    market: str,
    model_name: str,
    miss_rows: pd.DataFrame,
    top_n: int,
) -> pd.DataFrame:
    """外れの日の行に統合モデルを当て、特徴量ごとの |SHAP| の平均と順位を返す。

    Args:
        market: マーケット識別子
        model_name: 統合モデル名（models/unified/<名>.joblib）
        miss_rows: stock_features の外れの日の行
        top_n: 返す特徴量数

    Returns:
        列 [feature, shap_mean, shap_rank] の DataFrame。feature は miss_rows の
        元の列名。出せないときは空の DataFrame。
    """
    try:
        import shap
    except ImportError:
        logger.warning("shap が無いので統合モデルの寄与を出せない: %s", model_name)
        return pd.DataFrame()

    try:
        model = load_unified_model(model_name)
    except FileNotFoundError:
        logger.warning("統合モデルが無いので寄与を出せない: %s", model_name)
        return pd.DataFrame()

    expected = resolve_expected_features(model)
    if not expected:
        logger.warning("統合モデルの特徴量名が分からない: %s", model_name)
        return pd.DataFrame()

    X, original_names = _build_matrix(market, miss_rows, expected)
    if X is None:
        return pd.DataFrame()

    try:
        estimator = getattr(model, "model", model)
        values = shap.TreeExplainer(estimator).shap_values(X)
        if isinstance(values, list):
            values = values[0]
        mean_abs = pd.DataFrame(values, columns=expected).abs().mean()
    except Exception:
        logger.error("統合モデルの SHAP 計算エラー: %s", model_name, exc_info=True)
        return pd.DataFrame()

    mean_abs = mean_abs[[c for c in mean_abs.index if c in original_names]].dropna()
    ranked = mean_abs.sort_values(ascending=False).head(top_n)
    return pd.DataFrame(
        {
            "feature": [original_names[c] for c in ranked.index],
            "shap_mean": [float(v) for v in ranked.values],
            "shap_rank": list(range(1, len(ranked) + 1)),
        }
    )


def _build_matrix(
    market: str,
    miss_rows: pd.DataFrame,
    expected: list[str],
) -> tuple[Optional[pd.DataFrame], dict[str, str]]:
    """学習と同じ正規化の列名で、統合モデルの特徴量の行列を作る。"""
    original_names: dict[str, str] = {}
    for col in miss_rows.columns:
        original_names.setdefault(normalize_col(str(col)), str(col))

    X = miss_rows.copy()
    X.columns = [normalize_col(str(c)) for c in X.columns]
    X = X.loc[:, ~X.columns.duplicated()]
    X["market_encoded"] = MARKET_CODES.get(market, -1)
    present = [c for c in expected if c in X.columns and c != "market_encoded"]
    if not present:
        logger.warning("外れの日の行に統合モデルの特徴量が1つも無い")
        return None, original_names
    X = X.reindex(columns=expected)
    X = X.apply(pd.to_numeric, errors="coerce").astype(float)
    return X, original_names
