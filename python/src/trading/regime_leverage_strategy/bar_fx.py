"""レジームレバレッジ戦略の日次の回で、過去の足の日のドル円を選ぶ(#3017)。

前の回の後に2本以上の足を判定する回で、最後でない足の決済をその足の日のレートで書くため、
_load_latest_usdjpy が読んだ表から、足の日以前の最後の行の終値を取る。新しい取得はしない。
"""

from __future__ import annotations

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def usdjpy_at_bar(fx_df: pd.DataFrame, bar_date: object, latest_rate: float) -> float:
    """bar_date 以前の最後のドル円の終値を返す。

    足の日以前の行が無い、または終値が NaN・0以下なら、latest_rate を返して WARNING を出す
    (決済は止めない)。
    """
    day = pd.Timestamp(bar_date).date()
    on_or_before = [pd.Timestamp(ts).date() <= day for ts in fx_df.index]
    closes = fx_df.loc[on_or_before, "Close"]
    if not closes.empty:
        rate = float(closes.iloc[-1])
        if not pd.isna(rate) and rate > 0:
            return rate
    logger.warning(
        "レジームレバレッジ戦略(日次): 足の日のドル円が無いか不正のため、今のレートで書きます"
        "(bar_date=%s, latest_rate=%s)",
        day,
        latest_rate,
    )
    return latest_rate
