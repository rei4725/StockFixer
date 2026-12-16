"""学習・バックテストの列名の正規化が normalize_col と同じ列名を返すこと（#3422）。

学習（銘柄別・統合）とバックテストは、もとは normalize_col と同じ正規表現の写しを
持っていた。写しを消して正本を呼ぶ形に変えても、列名が変わらないことを確かめる。
"""

import re

import pandas as pd

from src.backtest.pipeline import features as backtest_features
from src.prediction import unified_model_pipeline
from src.prediction.training_pipeline import _features as training_features
from src.utils.data_path_utils import normalize_col


def _old_copy(col) -> str:
    """消した写しと同じ式。"""
    return re.sub(r"[^0-9a-zA-Z_]", "_", str(col))


def test_old_copy_and_normalize_col_return_same_columns():
    df = pd.DataFrame(
        [[1, 2, 3, 4, 5, 6]],
        columns=["a-b", "c.d", "日本", "rsi_14", "x y(z)", 7],
    )

    old = [_old_copy(c) for c in df.columns]
    new = [normalize_col(c) for c in df.columns]

    assert new == old
    assert new == ["a_b", "c_d", "__", "rsi_14", "x_y_z_", "7"]


def test_three_modules_use_the_single_normalize_col():
    assert training_features.normalize_col is normalize_col
    assert unified_model_pipeline.normalize_col is normalize_col
    assert backtest_features.normalize_col is normalize_col
