"""向きの的中率と並べて見る物差し（#1309）。

direction_match は向きだけで決まるため、予想がほとんど「上がる」のときは、的中率が
その期間に実際に上がった割合をほぼそのまま測る。腕と相場の向きを見分けるため、
次の物差しを出す（direction_match の意味は変えない）。

- actual_up_rate: 実際に上がった割合（actual_ratio >= 0。direction_match と同じ境）
- predicted_up_rate: 上がると予想した割合（predicted_ratio >= 0）
- majority_baseline_accuracy: 常に多い方を言った場合の的中率。行に market の列があれば、市場ごとに
  その市場の多い方を言った的中の件数を足して全体の行数で割る（#3387。jp と us の向きが逆の日に
  混ぜた上げ率から1つの多数派を出すと、どの市場でも基準に負ける予想が全体では上回って見える）
- majority_basis: 多数派の基準の数え方の印（market は市場ごと、pooled は市場を混ぜた数え方。
  印の無い前の値は pooled）
- hit_rate_minus_up_rate: 的中率 - 実際に上がった割合（全部「上がる」と言うと 0）
- hit_rate_minus_majority: 的中率 - 常に多い方を言った場合の的中率
- mae: |predicted_ratio - actual_ratio| の平均
- mean_abs_predicted_ratio / mean_abs_actual_ratio: 予想と実際の大きさの平均
- rank_corr: predicted_ratio と actual_ratio の順位相関（Spearman）
- abs_rank_corr: |predicted_ratio| と |actual_ratio| の順位相関（Spearman）
  （順位相関は、予想の標準偏差が CONSTANT_PREDICTION_STD より小さいと None、#1967）
- prediction_std: 同じ日の銘柄の間の予想の標準偏差の中央値（日の列が無ければ全行の標準偏差）
- daily_rank_corr: 同じ日の銘柄の間の rank_corr の平均（日の列が無ければ None、#1796）
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from src.prediction.constant_prediction import is_constant_prediction

BASELINE_METRIC_KEYS: tuple[str, ...] = (
    "n_baseline",
    "actual_up_rate",
    "predicted_up_rate",
    "majority_baseline_accuracy",
    "majority_basis",
    "hit_rate_minus_up_rate",
    "hit_rate_minus_majority",
    "mae",
    "mean_abs_predicted_ratio",
    "mean_abs_actual_ratio",
    "rank_corr",
    "abs_rank_corr",
    "prediction_std",
    "daily_rank_corr",
)


# 多数派の基準の数え方の印（#3387）
MAJORITY_BASIS_MARKET = "market"
MAJORITY_BASIS_POOLED = "pooled"


def _empty_metrics() -> dict:
    metrics: dict = {key: None for key in BASELINE_METRIC_KEYS}
    metrics["n_baseline"] = 0
    return metrics


def _spearman(x: pd.Series, y: pd.Series) -> Optional[float]:
    """順位の Pearson 相関を返す（scipy を使わない）。値が1種類しかなければ None。

    x は予想の側。標準偏差が CONSTANT_PREDICTION_STD より小さければ定数と見なし None を返す。
    定数のモデルでも浮動小数の丸めで 1e-16 の桁の揺れが残り、順位が付いてしまうため（#1967）。
    """
    if len(x) < 2:
        return None
    if is_constant_prediction(float(x.std(ddof=1))):
        return None
    rx = x.rank(method="average")
    ry = y.rank(method="average")
    if rx.nunique() < 2 or ry.nunique() < 2:
        return None
    val = rx.corr(ry)
    return float(val) if not pd.isna(val) else None


def _day_col(rows: pd.DataFrame) -> Optional[str]:
    """日の列の名前（date を先に見る）。無ければ None。"""
    return next((c for c in ("date", "predicted_at") if c in rows.columns), None)


def _daily_rank_corr_items(
    pred: pd.Series, actual: pd.Series, rows: pd.DataFrame, valid: pd.Series
) -> list[tuple[str, float]]:
    """数えられる日ごとの (日の鍵, 銘柄の間の Spearman) を日の鍵の順で返す。

    銘柄が2つより少ない日と、その日の予想か実際が定数の日（予想は標準偏差が
    CONSTANT_PREDICTION_STD より小さい日、#1967）は数えない。日の列が無ければ空。
    """
    day_col = _day_col(rows)
    if day_col is None:
        return []
    days = rows[day_col][valid].to_numpy()
    items = []
    for day, idx in pred.groupby(days).groups.items():
        corr = _spearman(pred.loc[idx], actual.loc[idx])
        if corr is not None:
            items.append((str(day), corr))
    return items


def _daily_rank_corr(
    pred: pd.Series, actual: pd.Series, rows: pd.DataFrame, valid: pd.Series
) -> Optional[float]:
    """日ごとの銘柄の間の Spearman の平均を返す（#1796）。

    日の水準の差を銘柄の並べの腕と取り違えないため。数えない日は _daily_rank_corr_items と同じ。
    日の列が無いか、数えられる日が無ければ None。
    """
    corrs = [corr for _, corr in _daily_rank_corr_items(pred, actual, rows, valid)]
    return float(sum(corrs) / len(corrs)) if corrs else None


def daily_rank_corr_items(rows: pd.DataFrame) -> list[tuple[str, float]]:
    """行から、数えられる日ごとの (日の鍵, 銘柄の間の Spearman) を返す（#2519）。

    平均は baseline_metrics の daily_rank_corr と同じ値になる。列が無い・行が無いときは空。
    """
    if rows is None or rows.empty:
        return []
    if "predicted_ratio" not in rows.columns or "actual_ratio" not in rows.columns:
        return []
    pred = pd.to_numeric(rows["predicted_ratio"], errors="coerce")
    actual = pd.to_numeric(rows["actual_ratio"], errors="coerce")
    valid = pred.notna() & actual.notna()
    return _daily_rank_corr_items(pred[valid], actual[valid], rows, valid)


def _prediction_std(pred: pd.Series, rows: pd.DataFrame, valid: pd.Series) -> Optional[float]:
    """予想の標準偏差を返す。日の列があれば同じ日の中で測り、その中央値を返す。

    日をまたいだ値の動きを「銘柄の間のばらつき」と取り違えないため。2行以上の日が無ければ None。
    """
    day_col = _day_col(rows)
    if day_col is None:
        stds = pd.Series([pred.std(ddof=1)])
    else:
        stds = pred.groupby(rows[day_col][valid].to_numpy()).std(ddof=1)
    stds = stds.dropna()
    return float(stds.median()) if not stds.empty else None


def _majority(actual_up: pd.Series, rows: pd.DataFrame, valid: pd.Series) -> tuple[float, str]:
    """常に多い方を言った場合の的中率と、その数え方の印を返す（#3387）。

    market の列があれば、市場ごとの多い方の的中の件数を足して全体の行数で割る。
    1市場だけなら混ぜた数え方と同じ値になる。
    """
    if "market" not in rows.columns:
        up_rate = float(actual_up.mean())
        return max(up_rate, 1.0 - up_rate), MAJORITY_BASIS_POOLED
    markets = rows["market"][valid].astype(str).to_numpy()
    by_market = actual_up.groupby(markets)
    hits = sum(
        max(int(up), int(size) - int(up)) for up, size in zip(by_market.sum(), by_market.size())
    )
    return hits / len(actual_up), MAJORITY_BASIS_MARKET


def baseline_metrics(rows: pd.DataFrame) -> dict:
    """予想の変化率と実際の変化率がそろった行から、基準の的中率などを返す。

    Args:
        rows: predicted_ratio と actual_ratio の列を持つ prediction_accuracy の行。
            market の列を外して渡すと、多数派の基準を市場を混ぜて数える（印の無い前の値と比べるとき）

    Returns:
        BASELINE_METRIC_KEYS の dict（行が無いときは n_baseline=0、他は None）
    """
    if rows is None or rows.empty:
        return _empty_metrics()
    if "predicted_ratio" not in rows.columns or "actual_ratio" not in rows.columns:
        return _empty_metrics()
    pred = pd.to_numeric(rows["predicted_ratio"], errors="coerce")
    actual = pd.to_numeric(rows["actual_ratio"], errors="coerce")
    valid = pred.notna() & actual.notna()
    pred = pred[valid]
    actual = actual[valid]
    if pred.empty:
        return _empty_metrics()

    predicted_up = pred >= 0
    actual_up = actual >= 0
    hit_rate = float((predicted_up == actual_up).mean())
    up_rate = float(actual_up.mean())
    majority, majority_basis = _majority(actual_up, rows, valid)
    return {
        "n_baseline": int(len(pred)),
        "actual_up_rate": up_rate,
        "predicted_up_rate": float(predicted_up.mean()),
        "majority_baseline_accuracy": majority,
        "majority_basis": majority_basis,
        "hit_rate_minus_up_rate": hit_rate - up_rate,
        "hit_rate_minus_majority": hit_rate - majority,
        "mae": float((pred - actual).abs().mean()),
        "mean_abs_predicted_ratio": float(pred.abs().mean()),
        "mean_abs_actual_ratio": float(actual.abs().mean()),
        "rank_corr": _spearman(pred, actual),
        "abs_rank_corr": _spearman(pred.abs(), actual.abs()),
        "prediction_std": _prediction_std(pred, rows, valid),
        "daily_rank_corr": _daily_rank_corr(pred, actual, rows, valid),
    }
