"""順位相関の t を読める取引日の数の線（#3510）と、読み返しの表で t を空にする判定（#3622）。

書く側（prediction/rank_corr_tstat.py）は別々の取引日がこの数より少なければ t を None にする。
読む側の reporting の表（accuracy_trend・shadow_trend）は、#3510 の前に取引日2〜4日で書かれた
t を、同じ線で空にして並べる。prediction と reporting は BC の独立の契約で互いを import
できないため、両方が参照できる共有カーネルに1か所で置く（daily_rank_corr_basis と同じ形）。
"""

from typing import Optional

# t を出すのに要る、別々の取引日の数の下限（1週の取引日、#3510）
MIN_RANK_CORR_T_TRADING_DAYS = 5


def readable_rank_corr_t(
    t_stat: Optional[float], n_trading_days: Optional[float]
) -> Optional[float]:
    """取引日の数が線に届く t だけを返す。届かない・数が分からないときは None。"""
    if t_stat is None or n_trading_days is None:
        return None
    return t_stat if n_trading_days >= MIN_RANK_CORR_T_TRADING_DAYS else None
