"""テストの口に渡す、分割の段差の無い直近の足（#3577）

holding_split_factor は段差を見る足（get_ohlcv）が読めないと None を返して判定を止めるので、
MagicMock の口には段差の無い足を持たせる。
"""

import pandas as pd


def no_split_step_bars(price: float = 500.0) -> pd.DataFrame:
    """終値が一定の 10 本の日足（記録待ちの分割の段差が無い）"""
    return pd.DataFrame({"Close": [price] * 10}, index=pd.bdate_range(end="2026-08-31", periods=10))
