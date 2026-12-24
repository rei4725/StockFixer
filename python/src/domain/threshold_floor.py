"""売買の閾値の床 (#3858)

本番の 8:50 の発注とバックテストのシグナルが、同じ床を当てるよう、ここ1か所に置く。

- 基準の閾値が 0 以下なら、既定の閾値 (BUY_THRESHOLD) の絶対値に置き換える
- 予想の変化の絶対値が最小の変化 (MIN_CHANGE_RATIO) 未満なら、買いも売りもしない (R-214)
"""

from __future__ import annotations

import pandas as pd


def floor_base_threshold(threshold: float, fallback: float) -> float:
    """基準の閾値の絶対値を返す。0 以下なら fallback の絶対値に置き換える。"""
    value = abs(float(threshold))
    if value <= 0:
        value = abs(float(fallback))
    return value


def is_small_change(diff_ratio: float, min_change: float) -> bool:
    """予想の変化の絶対値が min_change 未満なら True。NaN は False。"""
    return abs(float(diff_ratio)) < min_change


def small_change_mask(pred: pd.Series, min_change: float) -> pd.Series:
    """予想の系列で、変化の絶対値が min_change 未満の足を True にする。NaN は False。"""
    return pred.abs() < min_change
