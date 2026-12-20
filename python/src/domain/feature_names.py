"""特徴量の列の名前の決まり（作る側の market_data と、読む側の prediction・backtest が共有する）。"""

SAME_DAY_FEATURE_SUFFIX = "_lag0"


def is_same_day_feature(column: str) -> bool:
    """行の日の足の値（lag0）の列なら True（#2199）。

    その日の引けの後にしか分からない値なので、引けの後に予想する統合モデルだけが使う。
    銘柄別モデルとバックテストは stock_features から読んだ後に外す。
    """
    return str(column).endswith(SAME_DAY_FEATURE_SUFFIX)
