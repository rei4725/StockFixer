"""採点の JSON の業種・予想の大きさの内訳を日をまたいで並べる（#1927）。

書く側（prediction/accuracy_report.py）はモデル・ホライズンごとに by_sector（業種名ごと）と
by_magnitude（|予想| の五分位 q1〜q5）を毎日書くが、読み返す道が無かった。ここでは読むだけで、
日・モデル・ホライズン・内訳の種類・区分ごとの表と、区分ごとの直近 N 日の n_scored で
重みを付けた平均を作る。本番のジョブには組み込まない。

- ファイルの読み込みは accuracy_trend.load_accuracy_reports をそのまま使う
- 内訳の無い日・空の内訳（{}）は行を作らない。値が null・鍵の無い値は欠け（NaN）にする
- 重み付きの平均の N 日は、モデル・ホライズンの組ごとに、その内訳の行がある日の直近 N 日。
  物差しの値と n_scored の両方が読め、n_scored が正の行だけを平均に入れる
- version_since の列（両方の表の右端、#2336）は、各欄の版の境の時刻（鍵の無い古い JSON・None は
  空。accuracy_trend の _set_version と同じ扱い）。要約は版の境ごとにも分け、同じ版の日だけで直近
  N 日と重み付き平均を取り、入れ替え・学び直しの前の版の日を今の版の平均に入れない
- magnitude_basis の列（区分の右、#3279）は、by_magnitude の五分位の切り方の印（欄の
  magnitude_basis）。印の無い前の JSON は市場を混ぜて切った分位なので LEGACY_MAGNITUDE_BASIS に
  する。by_sector の行は空。要約は切り方ごとにも分け、混ぜて切った日と市場ごとに切った日を
  同じ平均に入れない
- market_sector（#3335）は by_market_sector（{市場: {業種: 物差し}}、#3322）を読み、区分を
  <市場>:<業種> にする。by_sector は jp と us を混ぜて数えるため、業種の的中がその日の市場の
  割合で入れ替わる。区分が市場ごとに分かれるので、要約の重み付き平均も市場ごとの n_scored だけで
  取る。by_market_sector の無い前の日は行を作らない（混ぜた by_sector で埋めない）
- majority_basis の列（magnitude_basis の右、#3412）は、区分の多数派の基準の数え方の印（印の無い
  前の JSON は市場を混ぜた pooled）。by_sector と by_magnitude の区分は jp と us を混ぜるので、要約を
  数え方ごとにも分ける。market_sector の区分は1市場で値が変わらないので分けず、印は直近の日のものを出す
- daily_rank_corr の列（rank_corr の右、#3419）は、区分の行を市場と取引日ごとに束ねた順位相関の平均。
  rank_corr は jp と us を混ぜた1つの Spearman で、市場の間の水準の差を銘柄の並べに数えるため、
  向きの割れた日に符号が逆になる。daily_rank_corr_basis の列（区分の右）は JSON の頭の束ね方の印
  （印の無い古い JSON は accuracy_trend の LEGACY_BASIS）。要約は束ね方ごとにも分ける
"""

import math
from typing import Any

import pandas as pd

from src.reporting.accuracy_trend import (
    BASIS_COLUMN,
    LEGACY_BASIS,
    MAJORITY_BASIS_COLUMN,
    VERSION_COLUMN,
    load_accuracy_reports,
    majority_basis_of,
)
from src.reporting.json_reports import number_or_nan
from src.utils.logger import get_logger

logger = get_logger(__name__)

BREAKDOWN_KINDS: dict[str, str] = {
    "sector": "by_sector",
    "magnitude": "by_magnitude",
    "market_sector": "by_market_sector",
}
# market_sector の区分の名前の形（<市場>:<業種>）の区切り
MARKET_SECTOR_SEPARATOR = ":"
MAGNITUDE_BASIS_COLUMN = "magnitude_basis"
# 印の無い前の JSON の by_magnitude の切り方（市場を混ぜた順位）
LEGACY_MAGNITUDE_BASIS = "pooled"
BREAKDOWN_METRICS: tuple[str, ...] = (
    "direction_accuracy",
    "majority_baseline_accuracy",
    "hit_rate_minus_majority",
    "predicted_up_rate",
    "rank_corr",
    "daily_rank_corr",
)
_GROUP_COLUMNS = ["model", "horizon", "kind", "bucket"]
_KEY_COLUMNS = ["date"] + _GROUP_COLUMNS
_BASIS_COLUMNS = [BASIS_COLUMN, MAGNITUDE_BASIS_COLUMN, MAJORITY_BASIS_COLUMN]
_BASE_COLUMNS = (
    _KEY_COLUMNS + _BASIS_COLUMNS + ["n_scored"] + list(BREAKDOWN_METRICS) + [VERSION_COLUMN]
)
# 多数派の基準の数え方で分けない、1市場だけの区分の内訳（#3412）
_SINGLE_MARKET_KINDS = ("market_sector",)
_SUMMARY_COLUMNS = (
    _GROUP_COLUMNS
    + _BASIS_COLUMNS
    + ["first_date", "last_date", "n_days", "n_scored_total"]
    + [f"{metric}_wavg" for metric in BREAKDOWN_METRICS]
    + [VERSION_COLUMN]
)


def _rank_corr_basis(report: dict) -> str:
    """JSON の頭の daily_rank_corr の束ね方の印。無い（古い）JSON は LEGACY_BASIS とする（#3419）。"""
    basis = report.get(BASIS_COLUMN)
    return basis if isinstance(basis, str) and basis else LEGACY_BASIS


def _magnitude_basis(section: dict, kind: str) -> str:
    if kind != "magnitude":
        return ""
    basis = section.get(MAGNITUDE_BASIS_COLUMN)
    return basis if isinstance(basis, str) else LEGACY_MAGNITUDE_BASIS


def _flat_buckets(breakdown: dict, kind: str) -> dict:
    """内訳を {区分名: 物差し} にする。market_sector は {市場: {業種: 物差し}} を <市場>:<業種> にする。"""
    if kind != "market_sector":
        return breakdown
    flat: dict = {}
    for market, by_sector in breakdown.items():
        if not isinstance(by_sector, dict):
            continue
        for sector, bucket_section in by_sector.items():
            flat[f"{market}{MARKET_SECTOR_SEPARATOR}{sector}"] = bucket_section
    return flat


def _report_rows(report: dict, kind: str) -> list[dict]:
    key = BREAKDOWN_KINDS[kind]
    day = str(report.get("date", ""))
    models = report.get("models")
    if not isinstance(models, dict):
        logger.warning("採点の JSON %s に models が無いため飛ばす", day)
        return []
    rank_basis = _rank_corr_basis(report)
    rows: list[dict] = []
    for model, by_horizon in models.items():
        if not isinstance(by_horizon, dict):
            continue
        for horizon, section in by_horizon.items():
            if not isinstance(section, dict):
                continue
            breakdown = section.get(key)
            if not isinstance(breakdown, dict):
                continue
            since = section.get(VERSION_COLUMN)
            version = since if isinstance(since, str) else ""
            basis = _magnitude_basis(section, kind)
            for bucket, bucket_section in sorted(_flat_buckets(breakdown, kind).items()):
                if not isinstance(bucket_section, dict):
                    continue
                row: dict[str, Any] = {
                    "date": day,
                    "model": str(model),
                    "horizon": str(horizon),
                    "kind": kind,
                    "bucket": str(bucket),
                    BASIS_COLUMN: rank_basis,
                    MAGNITUDE_BASIS_COLUMN: basis,
                    MAJORITY_BASIS_COLUMN: majority_basis_of(bucket_section),
                    "n_scored": number_or_nan(bucket_section.get("n_scored")),
                }
                for metric in BREAKDOWN_METRICS:
                    row[metric] = number_or_nan(bucket_section.get(metric))
                row[VERSION_COLUMN] = version
                rows.append(row)
    return rows


def build_breakdown_trend(reports: list[dict], kind: str) -> pd.DataFrame:
    """日・モデル・ホライズン・内訳の種類・区分ごとの n_scored と物差しの表を返す。"""
    if kind not in BREAKDOWN_KINDS:
        raise ValueError(f"kind は {sorted(BREAKDOWN_KINDS)} のどれか: {kind}")
    rows = [row for report in reports for row in _report_rows(report, kind)]
    df = pd.DataFrame(rows, columns=_BASE_COLUMNS)
    for column in ["n_scored"] + list(BREAKDOWN_METRICS):
        df[column] = pd.to_numeric(df[column], errors="coerce").astype(float)
    return df.sort_values(_KEY_COLUMNS, kind="stable").reset_index(drop=True)


def _weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    usable = values.notna() & weights.notna() & (weights > 0)
    total = float(weights[usable].sum())
    if total <= 0:
        return math.nan
    return float((values[usable] * weights[usable]).sum() / total)


def summarize_breakdown_trend(df: pd.DataFrame, window: int) -> pd.DataFrame:
    """区分ごとの直近 window 日の n_scored で重みを付けた平均の表を返す。

    直近 window 日は、モデル・ホライズン・版の境（version_since）の組ごとに行のある日を新しい
    順に数える。列の <物差し>_wavg は、値と n_scored の読める行の sum(値×n_scored)/sum(n_scored)。
    版の境の違う日は別の行にし、同じ平均に入れない（#2336）。by_magnitude の切り方の違う日も
    同じように別の行にする（#3279）。多数派の基準の数え方の違う日も別の行にする。ただし
    1市場の market_sector は分けず、印の列は直近の日の印にする（#3412）。daily_rank_corr の
    束ね方の印（daily_rank_corr_basis）の違う日も別の行にする（#3419）。
    """
    if window < 1:
        raise ValueError(f"window は1以上: {window}")
    summaries: list[dict] = []
    majority_key = df[MAJORITY_BASIS_COLUMN].where(~df["kind"].isin(_SINGLE_MARKET_KINDS), "")
    pair_columns = ["model", "horizon", VERSION_COLUMN, BASIS_COLUMN, MAGNITUDE_BASIS_COLUMN]
    pair_keys = [df[c] for c in pair_columns]
    for _, pair in df.groupby(pair_keys + [majority_key], sort=True):
        version = str(pair[VERSION_COLUMN].iloc[0])
        rank_basis = str(pair[BASIS_COLUMN].iloc[0])
        basis = str(pair[MAGNITUDE_BASIS_COLUMN].iloc[0])
        recent_days = sorted(pair["date"].unique())[-window:]
        recent = pair[pair["date"].isin(recent_days)]
        for keys, group in recent.groupby(_GROUP_COLUMNS, sort=True):
            summary: dict[str, Any] = dict(zip(_GROUP_COLUMNS, keys))
            summary[BASIS_COLUMN] = rank_basis
            summary[MAGNITUDE_BASIS_COLUMN] = basis
            latest = group.sort_values("date", kind="stable")
            summary[MAJORITY_BASIS_COLUMN] = str(latest[MAJORITY_BASIS_COLUMN].iloc[-1])
            summary[VERSION_COLUMN] = version
            summary.update(
                {
                    "first_date": str(group["date"].min()),
                    "last_date": str(group["date"].max()),
                    "n_days": int(group["date"].nunique()),
                    "n_scored_total": float(group["n_scored"].sum(min_count=1)),
                }
            )
            for metric in BREAKDOWN_METRICS:
                summary[f"{metric}_wavg"] = _weighted_mean(group[metric], group["n_scored"])
            summaries.append(summary)
    return pd.DataFrame(summaries, columns=_SUMMARY_COLUMNS)


def load_breakdown_trend(accuracy_dir: str, kind: str) -> pd.DataFrame:
    """accuracy_dir の JSON を読み、内訳の日ごとの表を返す。"""
    return build_breakdown_trend(load_accuracy_reports(accuracy_dir), kind)
