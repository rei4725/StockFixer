"""売買の閾値の倍率の式 (#3844)

予想の系列の散らばりに応じて、売買の閾値に掛ける倍率を決める。
バックテストの閾値 (backtest.task._build_threshold_series) が使う式を、
ここ1か所に置く。
"""

from __future__ import annotations

import pandas as pd

DEFAULT_SCALE_WINDOW = 20
DEFAULT_MIN_SCALE = 0.5
DEFAULT_MAX_SCALE = 2.0
NEUTRAL_SCALE = 1.0


def threshold_scale_series(
    pred: pd.Series,
    window: int = DEFAULT_SCALE_WINDOW,
    min_scale: float = DEFAULT_MIN_SCALE,
    max_scale: float = DEFAULT_MAX_SCALE,
) -> pd.Series:
    """予想の系列から、日ごとの閾値の倍率を返す。

    倍率は予想の rolling std を基準で割り、min_scale〜max_scale で切る。
    基準は前日までの正の rolling std の expanding median とし、
    日 t の倍率が t より後の予想に依らないようにする (#848)。
    系列が短い所・基準がまだ無い所は 1.0。
    """
    min_periods = min(window, max(5, window // 2))
    rolling_std = pred.rolling(window=window, min_periods=min_periods).std()
    positive_std = rolling_std.where(rolling_std > 0)
    baseline = positive_std.expanding().median().shift(1)
    return (rolling_std / baseline).clip(lower=min_scale, upper=max_scale).fillna(NEUTRAL_SCALE)


def latest_threshold_scale(
    pred: pd.Series,
    window: int = DEFAULT_SCALE_WINDOW,
    min_scale: float = DEFAULT_MIN_SCALE,
    max_scale: float = DEFAULT_MAX_SCALE,
) -> float:
    """予想の系列の最後の日の閾値の倍率を返す。系列が空なら 1.0。"""
    if pred.empty:
        return NEUTRAL_SCALE
    scale = threshold_scale_series(pred, window=window, min_scale=min_scale, max_scale=max_scale)
    return float(scale.iloc[-1])
