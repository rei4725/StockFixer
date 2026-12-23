"""
相関ゲートで、同じ回に全株を売る保有を外す部品（#3816・#2396）

8:50 の道（runner.py）が使い、16:30 の道（#3817）も使える。線の値と窓の日数はここで決めない。
"""

from typing import Collection


def exclude_exiting(held: Collection[str], exiting: Collection[str]) -> list[str]:
    """保有（約定待ちの BUY を含む）から、同じ回に全株の売りを出した銘柄を外して並べて返す。"""
    exiting_set = set(exiting)
    return sorted(s for s in set(held) if s not in exiting_set)
