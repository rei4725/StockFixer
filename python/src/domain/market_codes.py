"""市場の番号の表（特徴量 market_encoded の値、#2903）。

stock_features に書く行（market_data/pipeline.py）と、予想の行の補い
（prediction/unified_ensemble.py）が同じ表を読む。値を変えると学習済みのモデルの
入力が変わるので、変えるときは学習と予想の両方の道を合わせて変える。
"""

MARKET_CODES: dict[str, int] = {"us": 0, "jp": 1}
