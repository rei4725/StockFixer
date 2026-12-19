"""方向正解率の表を、n_samples で重み付けして1つの値にまとめる手伝い（#3638）。

週報の全体・市場ごとの平均正解率と、Claude 講評の全体平均方向正解率が使う。
"""

from typing import Any


def weighted_accuracy_mean(accuracy_df: Any) -> float:
    """direction_accuracy を n_samples で重み付けした平均を返す（#3638）。

    sum(direction_accuracy × n_samples) / sum(n_samples)。n_samples の列が無いか、
    使える n_samples（数で 0 より大きい）が1つも無いときは銘柄ごとの単純平均に倒す。
    """
    import pandas as pd

    simple = float(accuracy_df["direction_accuracy"].mean())
    if "n_samples" not in accuracy_df.columns:
        return simple
    acc = pd.to_numeric(accuracy_df["direction_accuracy"], errors="coerce")
    n = pd.to_numeric(accuracy_df["n_samples"], errors="coerce")
    valid = acc.notna() & n.notna() & (n > 0)
    total = float(n[valid].sum())
    if total <= 0:
        return simple
    return float((acc[valid] * n[valid]).sum()) / total
