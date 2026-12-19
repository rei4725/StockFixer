"""results/accuracy の日ごとの採点の JSON を読み返し、的中率の流れの表を作る（#1815）。

書く側（prediction/accuracy_report.py）の JSON は1日1ファイルで、的中率の流れを見るには
ファイルを1つずつ開くしかなかった。ここでは読むだけで、日・モデル・ホライズン・市場ごとの
物差しの表と、N 日の移動平均を作る。本番のジョブには組み込まない。

- 物差しは的中率・基準・rank_corr・predicted_up_rate の後ろに、予想と実際の大きさと
  予想の散らばり（mean_abs_predicted_ratio・mean_abs_actual_ratio・prediction_std、#2009）、
  さらにその後ろに actual_up_rate・abs_rank_corr・daily_rank_corr（#2102）
- 市場の ALL はその日のモデル・ホライズンの全体の値、それ以外は by_market の値
- 欠けた日（ファイルが無い日）は行を作らない。移動平均は、その組の行（値のある日）の
  直近 N 行で取り、値の無い（None・キーの無い古い JSON の）日は平均から外す
- 読めないファイル・形の違う JSON は警告を出して飛ばす
- 4週の窓（各欄の four_week とその by_market、#2013）は別の表（build_four_week_trend）にする。
  four_week の無い古い JSON・空の窓は値を空にした行を残す
- daily_rank_corr_basis の列（両方の表の右端、#2219）は、JSON の頭の印で、daily_rank_corr と
  prediction_std をどう束ねたか（market_day は市場と取引日ごと、印の無い古い JSON は predicted_at
  ごと）を表す。この2つの移動平均は束ね方ごとに分けて取り、古い値と新しい値を同じ平均に入れない
- majority_basis の列（daily_rank_corr_basis の右、#3412）は、各欄の多数派の基準の数え方の印
  （market は市場ごと、印の無い前の JSON は市場を混ぜた pooled）。ALL の行の
  majority_baseline_accuracy と hit_rate_minus_majority の移動平均は数え方ごとに分けて取る。
  1市場の行（by_market）は数え方で値が変わらないので分けない
- version_since の列（両方の表の右端、#2257）は、各欄の版の境の時刻（鍵の無い古い JSON・None は空）。
  移動平均は版の境ごとにも分けて取り、入れ替え・学び直しの前の版の日を今の版の平均に入れない
- 各欄の daily_rank_corr_tstat（順位相関の t と日数、#2519）は別の表（build_rank_corr_t_trend、
  #2703）にする。鍵の無い古い JSON の欄は行を作らない。取引日が5日より少ない行の t は空にし、
  取引日の数の列を並べる（#3622）
"""

from typing import Any, Optional

import pandas as pd

from src.domain.daily_rank_corr_basis import LEGACY_DAILY_RANK_CORR_BASIS
from src.domain.rank_corr_t_window import readable_rank_corr_t
from src.reporting.json_reports import finite_number, read_json_reports
from src.reporting.markdown_table import f4_cell, format_markdown_table
from src.utils.logger import get_logger

logger = get_logger(__name__)

TREND_METRICS: tuple[str, ...] = (
    "direction_accuracy",
    "majority_baseline_accuracy",
    "hit_rate_minus_majority",
    "rank_corr",
    "predicted_up_rate",
    # 予想の大きさと散らばり（#2009）。鍵があるのは 2026-11-06 以後のファイルだけ
    "mean_abs_predicted_ratio",
    "mean_abs_actual_ratio",
    "prediction_std",
    # 実際に上がった割合と順位相関の物差し（#2102）。daily_rank_corr は影の比べの勝ちの物差し。
    # daily_rank_corr の鍵があるのは 2026-11-16 以後のファイルだけ
    "actual_up_rate",
    "abs_rank_corr",
    "daily_rank_corr",
)
ALL_MARKETS = "ALL"
_KEY_COLUMNS = ["date", "model", "horizon", "market"]
_GROUP_COLUMNS = ["model", "horizon", "market"]
# 束ね方の印の列（#2219）。印の無い古い JSON は predicted_at ごとに束ねた値とみなす
BASIS_COLUMN = "daily_rank_corr_basis"
LEGACY_BASIS = LEGACY_DAILY_RANK_CORR_BASIS
# 束ね方で値が変わり、移動平均を束ね方ごとに分ける物差し
BASIS_METRICS: tuple[str, ...] = ("daily_rank_corr", "prediction_std")
# 多数派の基準の数え方の印の列（#3412）。印の無い前の JSON は市場を混ぜた数え方とみなす
MAJORITY_BASIS_COLUMN = "majority_basis"
LEGACY_MAJORITY_BASIS = "pooled"
# 数え方で値が変わり、ALL の行の移動平均を数え方ごとに分ける物差し
MAJORITY_METRICS: tuple[str, ...] = ("majority_baseline_accuracy", "hit_rate_minus_majority")
# 各欄の版の境の列（#2257）。鍵の無い古い JSON・None は空の文字列にし、空どうしは1つの組にする
VERSION_COLUMN = "version_since"
_TAIL_COLUMNS = [BASIS_COLUMN, MAJORITY_BASIS_COLUMN, VERSION_COLUMN]
_BASE_COLUMNS = _KEY_COLUMNS + ["n_scored"] + list(TREND_METRICS) + _TAIL_COLUMNS
# 4週の窓（four_week、#2013）の表の列。鍵の無い欄（古い JSON・by_market の n_days など）は空
FOUR_WEEK_METRICS: tuple[str, ...] = TREND_METRICS + (
    "n_days",
    "daily_direction_accuracy_mean",
)
_FOUR_WEEK_COLUMNS = _KEY_COLUMNS + ["n_scored"] + list(FOUR_WEEK_METRICS) + _TAIL_COLUMNS


def load_accuracy_reports(accuracy_dir: str) -> list[dict]:
    """accuracy_dir の YYYY-MM-DD.json を日付の順に読む（読めないものは飛ばす）。"""
    return read_json_reports(accuracy_dir, "*.json", "date", "採点の JSON", logger)


def _basis(report: dict) -> str:
    """JSON の頭の束ね方の印。無い（古い）JSON は predicted_at ごとの束ね方とする。"""
    basis = report.get(BASIS_COLUMN)
    return basis if isinstance(basis, str) and basis else LEGACY_BASIS


def majority_basis_of(section: dict) -> str:
    """欄の多数派の基準の数え方の印。無い（前の）欄は市場を混ぜた数え方とする（#3412）。"""
    basis = section.get(MAJORITY_BASIS_COLUMN)
    return basis if isinstance(basis, str) and basis else LEGACY_MAJORITY_BASIS


def _set_version(rows: list[dict], section: dict) -> None:
    """欄の版の境の時刻を行に写す。鍵の無い古い JSON・None は空の文字列にする（#2257）。"""
    since = section.get(VERSION_COLUMN)
    value = since if isinstance(since, str) else ""
    for row in rows:
        row[VERSION_COLUMN] = value


def _row(day: str, model: str, horizon: str, market: str, section: dict) -> dict:
    row: dict[str, Any] = {
        "date": day,
        "model": model,
        "horizon": horizon,
        "market": market,
        "n_scored": finite_number(section.get("n_scored")),
    }
    for metric in TREND_METRICS:
        row[metric] = finite_number(section.get(metric))
    row[MAJORITY_BASIS_COLUMN] = majority_basis_of(section)
    return row


def _report_rows(report: dict) -> list[dict]:
    day = str(report.get("date", ""))
    models = report.get("models")
    if not isinstance(models, dict):
        logger.warning("採点の JSON %s に models が無いため飛ばす", day)
        return []
    basis = _basis(report)
    rows: list[dict] = []
    for model, by_horizon in models.items():
        if not isinstance(by_horizon, dict):
            continue
        for horizon, section in by_horizon.items():
            if not isinstance(section, dict):
                continue
            start = len(rows)
            rows.append(_row(day, str(model), str(horizon), ALL_MARKETS, section))
            by_market = section.get("by_market")
            if isinstance(by_market, dict):
                for market, market_section in sorted(by_market.items()):
                    if isinstance(market_section, dict):
                        rows.append(
                            _row(day, str(model), str(horizon), str(market), market_section)
                        )
            _set_version(rows[start:], section)
    for row in rows:
        row[BASIS_COLUMN] = basis
    return rows


def build_accuracy_trend(reports: list[dict]) -> pd.DataFrame:
    """日・モデル・ホライズン・市場ごとの n_scored と TREND_METRICS の表を返す。"""
    rows = [row for report in reports for row in _report_rows(report)]
    df = pd.DataFrame(rows, columns=_BASE_COLUMNS)
    for column in ["n_scored"] + list(TREND_METRICS):
        df[column] = pd.to_numeric(df[column], errors="coerce").astype(float)
    return df.reset_index(drop=True)


def _four_week_row(day: str, model: str, horizon: str, market: str, window: dict) -> dict:
    row: dict[str, Any] = {
        "date": day,
        "model": model,
        "horizon": horizon,
        "market": market,
        "n_scored": finite_number(window.get("n_scored")),
    }
    for metric in FOUR_WEEK_METRICS:
        row[metric] = finite_number(window.get(metric))
    row[MAJORITY_BASIS_COLUMN] = majority_basis_of(window)
    return row


def _four_week_report_rows(report: dict) -> list[dict]:
    day = str(report.get("date", ""))
    models = report.get("models")
    if not isinstance(models, dict):
        logger.warning("採点の JSON %s に models が無いため飛ばす", day)
        return []
    basis = _basis(report)
    rows: list[dict] = []
    for model, by_horizon in models.items():
        if not isinstance(by_horizon, dict):
            continue
        for horizon, section in by_horizon.items():
            if not isinstance(section, dict):
                continue
            window = section.get("four_week")
            # four_week の無い古い JSON は、値を空にした ALL の行を残す
            window = window if isinstance(window, dict) else {}
            start = len(rows)
            rows.append(_four_week_row(day, str(model), str(horizon), ALL_MARKETS, window))
            by_market = window.get("by_market")
            if isinstance(by_market, dict):
                for market, market_window in sorted(by_market.items()):
                    if isinstance(market_window, dict):
                        rows.append(
                            _four_week_row(
                                day, str(model), str(horizon), str(market), market_window
                            )
                        )
            # 版の境は欄（four_week の外）にある
            _set_version(rows[start:], section)
    for row in rows:
        row[BASIS_COLUMN] = basis
    return rows


def build_four_week_trend(reports: list[dict]) -> pd.DataFrame:
    """各欄の four_week（4週の窓）を、日・モデル・ホライズン・市場ごとの行にした表を返す（#2013）。

    列は n_scored と FOUR_WEEK_METRICS。by_market の行に無い鍵（n_days など）は空にする。
    """
    rows = [row for report in reports for row in _four_week_report_rows(report)]
    df = pd.DataFrame(rows, columns=_FOUR_WEEK_COLUMNS)
    for column in ["n_scored"] + list(FOUR_WEEK_METRICS):
        df[column] = pd.to_numeric(df[column], errors="coerce").astype(float)
    return df.reset_index(drop=True)


def load_four_week_trend(accuracy_dir: str) -> pd.DataFrame:
    """accuracy_dir の JSON を読み、4週の窓の表を返す（#2013）。"""
    return build_four_week_trend(load_accuracy_reports(accuracy_dir))


RANK_CORR_T_KEY = "daily_rank_corr_tstat"
N_TRADING_DAYS = "daily_rank_corr_n_trading_days"
RANK_CORR_T_METRICS: tuple[str, ...] = (
    "daily_rank_corr_t",
    "daily_rank_corr_n_days",
    N_TRADING_DAYS,
    "lag",
)
_RANK_CORR_T_COLUMNS = _KEY_COLUMNS + list(RANK_CORR_T_METRICS) + [VERSION_COLUMN]


def _market_trading_days(values: dict) -> Optional[float]:
    """市場の欄の取引日の数。鍵の無い古い欄は市場と取引日の組の数（1市場では取引日の数）。"""
    n_trading = finite_number(values.get(N_TRADING_DAYS))
    return (
        n_trading if n_trading is not None else finite_number(values.get("daily_rank_corr_n_days"))
    )


def _all_trading_days(tstat: dict, market_days: list[Optional[float]]) -> Optional[float]:
    """全体の欄の取引日の数（#3622）。

    鍵の無い古い欄は by_market の取引日の数の最大とみなす。by_market が無ければ全体の
    daily_rank_corr_n_days（市場と取引日の組の数で、取引日の数より少なくない）とみなす。
    """
    n_trading = finite_number(tstat.get(N_TRADING_DAYS))
    if n_trading is not None:
        return n_trading
    known = [days for days in market_days if days is not None]
    if known:
        return max(known)
    return finite_number(tstat.get("daily_rank_corr_n_days"))


def _rank_corr_t_row(
    day: str,
    model: str,
    horizon: str,
    market: str,
    values: dict,
    lag: Any,
    n_trading_days: Optional[float],
) -> dict:
    # 取引日が線に届かない t（#3510 の前に書かれた値）は空にする（#3622）
    t_stat = readable_rank_corr_t(finite_number(values.get("daily_rank_corr_t")), n_trading_days)
    return {
        "date": day,
        "model": model,
        "horizon": horizon,
        "market": market,
        "daily_rank_corr_t": t_stat,
        "daily_rank_corr_n_days": finite_number(values.get("daily_rank_corr_n_days")),
        N_TRADING_DAYS: n_trading_days,
        "lag": finite_number(lag),
    }


def _rank_corr_t_report_rows(report: dict) -> list[dict]:
    day = str(report.get("date", ""))
    models = report.get("models")
    if not isinstance(models, dict):
        logger.warning("採点の JSON %s に models が無いため飛ばす", day)
        return []
    rows: list[dict] = []
    for model, by_horizon in models.items():
        if not isinstance(by_horizon, dict):
            continue
        for horizon, section in by_horizon.items():
            if not isinstance(section, dict):
                continue
            tstat = section.get(RANK_CORR_T_KEY)
            # 鍵の無い古い JSON の欄は行を作らない
            if not isinstance(tstat, dict):
                continue
            lag = tstat.get("lag")
            by_market = tstat.get("by_market")
            markets = (
                [(str(m), v) for m, v in sorted(by_market.items()) if isinstance(v, dict)]
                if isinstance(by_market, dict)
                else []
            )
            market_days = [_market_trading_days(values) for _, values in markets]
            start = len(rows)
            all_days = _all_trading_days(tstat, market_days)
            rows.append(
                _rank_corr_t_row(day, str(model), str(horizon), ALL_MARKETS, tstat, lag, all_days)
            )
            for (market, values), days in zip(markets, market_days):
                rows.append(
                    _rank_corr_t_row(day, str(model), str(horizon), market, values, lag, days)
                )
            _set_version(rows[start:], section)
    return rows


def build_rank_corr_t_trend(reports: list[dict]) -> pd.DataFrame:
    """各欄の daily_rank_corr_tstat（順位相関の Newey-West の t と日数、#2519）の表を返す（#2703）。

    行は日・モデル・ホライズン・市場ごと（全体は ALL、ほかは by_market を市場の名前の順）。
    列は daily_rank_corr_t・daily_rank_corr_n_days・daily_rank_corr_n_trading_days・lag・
    version_since。lag は欄の値を市場の行にも写す。
    daily_rank_corr_tstat の鍵の無い古い JSON の欄は行を作らない（値を空にした行は残さない）。
    鍵があり t が None（日数が足りない）の欄は、t を空にして行を残す。
    取引日の数が5日（MIN_RANK_CORR_T_TRADING_DAYS）より少ない・分からない行は、JSON に t の数が
    あっても空にする（#3510 の前に書かれた t、#3622）。取引日の数の鍵の無い古い欄は、市場の行は
    daily_rank_corr_n_days、全体の行は by_market の取引日の数の最大を取引日の数とみなして列に入れる。
    """
    rows = [row for report in reports for row in _rank_corr_t_report_rows(report)]
    df = pd.DataFrame(rows, columns=_RANK_CORR_T_COLUMNS)
    for column in RANK_CORR_T_METRICS:
        df[column] = pd.to_numeric(df[column], errors="coerce").astype(float)
    return df.reset_index(drop=True)


def load_rank_corr_t_trend(accuracy_dir: str) -> pd.DataFrame:
    """accuracy_dir の JSON を読み、順位相関の t と日数の表を返す（#2703）。"""
    return build_rank_corr_t_trend(load_accuracy_reports(accuracy_dir))


def add_moving_average(df: pd.DataFrame, window: int) -> pd.DataFrame:
    """モデル・ホライズン・市場の組ごとに、日付の順の直近 window 行の平均の列を足す。

    列の名前は <物差し>_ma<window>。値の無い日は平均から外す（窓に値が1つも無ければ NaN）。
    BASIS_METRICS は組をさらに束ね方の印で分け、同じ束ね方の直近 window 行で平均する（#2219）。
    どの物差しも組を版の境（version_since）でも分け、同じ版の日だけで平均する（#2257）。
    MAJORITY_METRICS は ALL の行の組を多数派の基準の数え方の印でも分ける。1市場の行は
    数え方で値が変わらないので分けない（#3412）。
    """
    if window < 1:
        raise ValueError(f"window は1以上: {window}")
    out = df.sort_values(_KEY_COLUMNS, kind="stable").reset_index(drop=True)
    group_columns = _GROUP_COLUMNS + [VERSION_COLUMN]
    grouped = out.groupby(group_columns, sort=False)
    by_basis = out.groupby(group_columns + [BASIS_COLUMN], sort=False)
    majority_key = out[MAJORITY_BASIS_COLUMN].where(out["market"] == ALL_MARKETS, "")
    by_majority = out.groupby([out[c] for c in group_columns] + [majority_key], sort=False)
    for metric in TREND_METRICS:
        groups = by_basis if metric in BASIS_METRICS else grouped
        if metric in MAJORITY_METRICS:
            groups = by_majority
        out[f"{metric}_ma{window}"] = groups[metric].transform(
            lambda s: s.rolling(window, min_periods=1).mean()
        )
    return out


def load_accuracy_trend(accuracy_dir: str, window: int) -> pd.DataFrame:
    """accuracy_dir の JSON を読み、移動平均つきの表を返す。"""
    return add_moving_average(build_accuracy_trend(load_accuracy_reports(accuracy_dir)), window)


def format_trend_markdown(df: pd.DataFrame) -> str:
    """表を Markdown の表の文字列にする（行が無ければ「データなし」）。"""
    return format_markdown_table(df, f4_cell)
