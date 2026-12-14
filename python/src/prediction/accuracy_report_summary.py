"""日次の採点の JSON（accuracy_report）の件数と的中率の集計の部品（#3166）。

状態を持たず、DataFrame を受けて dict か DataFrame を返すだけの関数を置く。
accuracy_report.py の行数を上限から離すため、中身を変えずに移した。
このモジュールは accuracy_report.py を import しない。
"""

from __future__ import annotations

import pandas as pd

from src.prediction.base_bar_date import _base_bar_date
from src.prediction.baseline_metrics import baseline_metrics

# 予想の動きの大きさの内訳（by_magnitude）の分位の数
MAGNITUDE_BINS = 5
# by_magnitude の切り方の印（#3279）。"market" は市場ごとの順位で切った分位。
# 印の無い前の日の JSON は、市場を混ぜた順位で切っている
MAGNITUDE_BASIS = "market"

_ACCURACY_COLUMNS = [
    "market",
    "symbol",
    "model_name",
    "predicted_at",
    "horizon",
    "predicted_ratio",
    "actual_ratio",
    "direction_match",
]


def _summary(rows: pd.DataFrame) -> dict:
    """件数・向きの的中率・平均の誤差（|予想の変化率 - 実際の変化率|）と、基準の的中率などの
    物差し（baseline_metrics、#1309）を返す。"""
    if rows.empty:
        summary: dict = {"n_scored": 0, "direction_accuracy": None, "mean_abs_error": None}
        summary.update(baseline_metrics(rows))
        return summary
    matches = rows["direction_match"].dropna().astype(bool)
    errors = rows["abs_error"].dropna()
    summary = {
        "n_scored": int(len(rows)),
        "direction_accuracy": float(matches.mean()) if len(matches) else None,
        "mean_abs_error": float(errors.mean()) if len(errors) else None,
    }
    summary.update(baseline_metrics(rows))
    return summary


def _row_base_day(predicted_at: str, market: str) -> str:
    """行の予想の基準の日（YYYYMMDD）を返す。日付が読めないときは先頭8字を返す。"""
    try:
        return _base_bar_date(predicted_at, market).strftime("%Y%m%d")
    except ValueError:
        return predicted_at[:8]


def _base_days(rows: pd.DataFrame) -> pd.Series:
    """行ごとの予想の基準の日（YYYYMMDD）を返す。

    predicted_at の UTC の日付で分けると、朝の回が落ちて JST の日中に動いた補完の回と
    次の朝の回が同じ日にまとまる（#987）。採点と同じ基準の日（#960）で分ける。
    """
    return pd.Series(
        [_row_base_day(str(p), str(m)) for p, m in zip(rows["predicted_at"], rows["market"])],
        index=rows.index,
        dtype=object,
    )


def _breakdown(rows: pd.DataFrame, keys: pd.Series) -> dict:
    """keys ごとの件数・的中率・平均の誤差を返す。"""
    if rows.empty:
        return {}
    return {str(key): _summary(group) for key, group in rows.groupby(keys, sort=True)}


def _magnitude_breakdown(rows: pd.DataFrame) -> dict:
    """|predicted_ratio| の五分位（q1 が小さい側）ごとの件数・的中率・平均の誤差を返す（#1813）。

    順位は市場ごとに取り、市場の中で五分位に切る（MAGNITUDE_BASIS、#3279）。市場を混ぜて
    切ると、予想の大きさの水準の違う市場の割合が分位ごとに偏り、分位の差が市場の割合の差になる。
    予想の値の読めない行は数えない。読める行が MAGNITUDE_BINS 件より少ない市場は
    五分位を切れないので分位に入れず、どの市場も切れない日は空にする。
    同じ値は行の順で分け、市場の中の各分位の件数をそろえる。
    """
    magnitude = pd.to_numeric(rows["predicted_ratio"], errors="coerce").abs().dropna()
    labels = [f"q{i + 1}" for i in range(MAGNITUDE_BINS)]
    parts: list[pd.Series] = []
    for _, market_magnitude in magnitude.groupby(rows.loc[magnitude.index, "market"], sort=True):
        if len(market_magnitude) < MAGNITUDE_BINS:
            continue
        ranks = market_magnitude.rank(method="first")
        parts.append(pd.qcut(ranks, MAGNITUDE_BINS, labels=labels).astype(str))
    if not parts:
        return {}
    bins = pd.concat(parts)
    scored = rows.loc[bins.index]
    return {label: _summary(scored[bins == label]) for label in labels}  # 小さい順に並べる


def _top_misses(rows: pd.DataFrame, top_n: int) -> list[dict]:
    """外れ（abs_error）の大きい順に top_n 件を返す。"""
    scored = rows.dropna(subset=["abs_error"])
    if scored.empty:
        return []
    top = scored.sort_values("abs_error", ascending=False, kind="stable").head(top_n)
    return [
        {
            "market": str(row["market"]),
            "symbol": str(row["symbol"]),
            "predicted_at": str(row["predicted_at"]),
            "predicted_ratio": float(row["predicted_ratio"]),
            "actual_ratio": float(row["actual_ratio"]),
            "abs_error": float(row["abs_error"]),
        }
        for _, row in top.iterrows()
    ]


def _with_abs_error(rows: pd.DataFrame) -> pd.DataFrame:
    """外れ（abs_error）と、日ごとの物差しの束ねの鍵（date、市場:取引日）を付けた写しを返す。

    1回の予想は jp と us を同じ predicted_at で書くので、回の時刻で束ねると市場の間の水準の差を
    銘柄の並べの腕と取り違える（#2141）。影の比べ（shadow_evaluation、#2072）と同じ束ね方。
    direction_match が NULL の行（記録待ちの分割の段差で採点を外した行）は落とし、
    採点の件数・日数・大きさの分位に数えない（#2357）。
    """
    if rows is None or rows.empty:
        rows = pd.DataFrame(columns=_ACCURACY_COLUMNS)
    rows = rows.dropna(subset=["direction_match"]).copy()
    # 0件の表は列の型が str と object に割れて足せないので、行ごとに作る
    rows["date"] = [f"{m}:{d}" for m, d in zip(rows["market"], _base_days(rows))]
    rows["abs_error"] = (
        pd.to_numeric(rows["predicted_ratio"], errors="coerce")
        - pd.to_numeric(rows["actual_ratio"], errors="coerce")
    ).abs()
    return rows
