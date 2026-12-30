"""results/paper の週ごとの紙の売買の成績の JSON を読み返し、週・市場ごとの表を作る（#1862）。

書く側（trading/paper_equity.py）の JSON は1週1ファイルで、週をまたいだ流れを見るには
ファイルを1つずつ開くしかなかった。ここでは読むだけで、週・市場ごとの1行の表と、
週の騰落率と超過の騰落率の複利の累計を作る。本番のジョブには組み込まない。

- #1792 より前の古い JSON には exposure・excess_basis・excess_return_unscaled が無い。
  その欄は空にする（古い excess_return は全額のベンチマークとの差）
- 週の騰落率の累計は市場ごとに取る。超過の騰落率の累計は、計算の印（excess_basis。
  古い週は印なし）が違う週をまたがないよう、市場と印の組ごとに分けて取る
- 値の無い（None の）週は累計に掛けず、その行の累計の欄は空にする
- 読めないファイル・形の違う JSON は警告を出して飛ばす
- 右端に、約定の値段で評価した銘柄と週末の終値の無い銘柄の数を置く（#2062）。
  鍵の無い古い週は空にし、累計の計算には使わない
- 週のファイルの最大の落ち込み・年率・Calmar と、ベンチマークの同じ3つ（#2209 の6つの鍵）を
  同じ名前の列で出す（#2736）。今の列の後ろ、累計の列の前に置き、累計と銘柄の数の4列は
  右端のままにする。鍵の無い古い週と null の週は空にし、累計の計算には使わない
- exposure の次に、日ごとの投資比率の週の最大 max_exposure を置く（#3176）。鍵の無い古い週は空
- 選び（include_cores。既定は偽）が真のときだけ、cores.allocation の行を market が allocation の
  行として今の列のまま足す（#3681）。鍵の無い週・null の週は行を作らない。累計は市場ごとなので
  allocation は別の群になる
- excess_basis の次に、us の行を核 regime の評価額で書いたかの印 core_source を置く（#3694）。
  鍵の無い週と null の週は空。週の騰落率の累計は、印の違う週をまたがないよう、市場と印の組
  ごとに分けて取る（印の無い週は鍵なしも null も1つの群）
- 超過の騰落率の累計も、市場・excess_basis・core_source の組ごとに分けて取り、核 regime の週と
  紙の約定の週を1本に混ぜない（#3704。core_source の印の無い週は週の累計と同じ1つの群）
- core_source の次に、us の行の比べる指数の通貨 benchmark_currency（JPY / USD）を置く（#3749）。
  鍵の無い週と null の週は空。累計の分け方には使わない
- benchmark_currency の次に、その行を計算したコードの版 code_version を置く（#3936）。鍵の無い
  古い週は空。累計の分け方には使わないので、版の違う週の混ざりはこの列で確かめる
- 銘柄の数の2列の後ろ（右端）に、分割の記録が取れない銘柄（split_fetch_failed）と記録待ちの
  分割の段差の銘柄（pending_split_step）の数を置く（#3792）。週の騰落率が空の週が分割の欠けに
  よるものかを表から読む。鍵の無い古い週と null の週は空にし、累計の計算には使わない
"""

import math
from typing import Any

import pandas as pd

from src.reporting.json_reports import bool_or_none, finite_number, read_json_reports
from src.reporting.markdown_table import format_markdown_table
from src.utils.logger import get_logger

logger = get_logger(__name__)

RETURN_METRICS: tuple[str, ...] = (
    "weekly_return",
    "benchmark_return",
    "excess_return",
    "excess_return_unscaled",
    "exposure",
    # 日ごとの投資比率の週の最大（#3176）。鍵の無い古い週は空
    "max_exposure",
)
# 週のファイルの最大の落ち込み・年率・Calmar（口座とベンチマーク。#2209・#2736）
DRAWDOWN_METRICS: tuple[str, ...] = (
    "max_drawdown",
    "annualized_return",
    "calmar",
    "benchmark_max_drawdown",
    "benchmark_annualized_return",
    "benchmark_calmar",
)
_KEY_COLUMNS = ["week", "start", "end", "market"]
_BASE_COLUMNS = (
    _KEY_COLUMNS
    + ["benchmark_ticker"]
    + list(RETURN_METRICS)
    + ["excess_basis", "core_source", "benchmark_currency", "code_version"]
    + ["fills", "partial_week"]
    + list(DRAWDOWN_METRICS)
)
CUM_WEEKLY_COLUMN = "cum_weekly_return"
CUM_EXCESS_COLUMN = "cum_excess_return"
# us の行を核 regime の評価額で書いたかの印の列（書く側の鍵と同じ名前。#3694）
CORE_SOURCE_COLUMN = "core_source"
# us の行の比べる指数の通貨の列（書く側の鍵と同じ名前。JPY / USD。#3710・#3749）
BENCHMARK_CURRENCY_COLUMN = "benchmark_currency"
# その行を計算したコードの版の列（書く側の鍵と同じ名前。#3936）
CODE_VERSION_COLUMN = "code_version"
_NO_BASIS = "__no_basis__"
_NO_CORE_SOURCE = "__no_core_source__"
# 表の右端に置く銘柄の数の列（#2062）。書く側の並びの長さで、鍵の無い古い週は空
COUNT_COLUMNS: dict[str, str] = {
    "valued_at_fill_price_count": "valued_at_fill_price",
    "missing_week_end_close_count": "missing_week_end_close",
    # 分割の記録が取れない銘柄と記録待ちの分割の段差の銘柄（#3792）
    "split_fetch_failed_count": "split_fetch_failed",
    "pending_split_step_count": "pending_split_step",
}
# 週のファイルの markets と並ぶ核の戦略の置き場と、その中の allocation の鍵（#3660・#3681）
CORES_KEY = "cores"
ALLOCATION_KEY = "allocation"


def load_paper_weekly_reports(paper_dir: str) -> list[dict]:
    """paper_dir の YYYY-Www.json を週の順に読む（読めないものは飛ばす）。"""
    return read_json_reports(paper_dir, "*-W*.json", "week", "紙の週の JSON", logger)


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _row(report: dict, market: str, section: dict) -> dict:
    row: dict[str, Any] = {
        "week": str(report.get("week", "")),
        "start": _text(report.get("start")),
        "end": _text(report.get("end")),
        "market": market,
        "benchmark_ticker": _text(section.get("benchmark_ticker")),
        "excess_basis": _text(section.get("excess_basis")),
        CORE_SOURCE_COLUMN: _text(section.get(CORE_SOURCE_COLUMN)),
        BENCHMARK_CURRENCY_COLUMN: _text(section.get(BENCHMARK_CURRENCY_COLUMN)),
        CODE_VERSION_COLUMN: _text(section.get(CODE_VERSION_COLUMN)),
        "fills": finite_number(section.get("fills")),
        "partial_week": bool_or_none(section.get("partial_week")),
    }
    for metric in RETURN_METRICS + DRAWDOWN_METRICS:
        row[metric] = finite_number(section.get(metric))
    for column, key in COUNT_COLUMNS.items():
        symbols = section.get(key)
        row[column] = float(len(symbols)) if isinstance(symbols, list) else None
    return row


def _report_rows(report: dict) -> list[dict]:
    markets = report.get("markets")
    if not isinstance(markets, dict):
        logger.warning("紙の週の JSON %s に markets が無いため飛ばす", report.get("week"))
        return []
    return [
        _row(report, str(market), section)
        for market, section in sorted(markets.items())
        if isinstance(section, dict)
    ]


def _core_rows(report: dict) -> list[dict]:
    """cores.allocation の行を market が allocation の行にする（鍵の無い週・null の週は無し）。"""
    cores = report.get(CORES_KEY)
    section = cores.get(ALLOCATION_KEY) if isinstance(cores, dict) else None
    return [_row(report, ALLOCATION_KEY, section)] if isinstance(section, dict) else []


def _compound(values: pd.Series) -> pd.Series:
    """値のある行だけを掛け合わせた複利の累計（値の無い行は NaN）。"""
    running = (1.0 + values.fillna(0.0)).cumprod() - 1.0
    return running.where(values.notna())


def build_paper_weekly_trend(reports: list[dict], include_cores: bool = False) -> pd.DataFrame:
    """週・市場ごとの成績の表に、週の騰落率と超過の騰落率の複利の累計の列を足して返す。

    include_cores が真のときだけ、核の allocation の行を market が allocation の行として足す（#3681）。
    """
    rows = [row for report in reports for row in _report_rows(report)]
    if include_cores:
        rows += [row for report in reports for row in _core_rows(report)]
    counts = pd.DataFrame(rows, columns=list(COUNT_COLUMNS))
    df = pd.DataFrame(rows, columns=_BASE_COLUMNS)
    for column in list(RETURN_METRICS) + ["fills"] + list(DRAWDOWN_METRICS):
        df[column] = pd.to_numeric(df[column], errors="coerce").astype(float)
    for column in COUNT_COLUMNS:
        counts[column] = pd.to_numeric(counts[column], errors="coerce").astype(float)
    order = df.sort_values(["week", "market"], kind="stable").index
    df = df.loc[order].reset_index(drop=True)
    counts = counts.loc[order].reset_index(drop=True)
    source_key = df[CORE_SOURCE_COLUMN].fillna(_NO_CORE_SOURCE)
    df[CUM_WEEKLY_COLUMN] = df.groupby([df["market"], source_key], sort=False)[
        "weekly_return"
    ].transform(_compound)
    basis_key = df["excess_basis"].fillna(_NO_BASIS)
    df[CUM_EXCESS_COLUMN] = df.groupby([df["market"], basis_key, source_key], sort=False)[
        "excess_return"
    ].transform(_compound)
    # 銘柄の数は累計の後ろ（右端）に置き、累計の計算には使わない（#2062）
    for column in COUNT_COLUMNS:
        df[column] = counts[column]
    return df


def load_paper_weekly_trend(paper_dir: str, include_cores: bool = False) -> pd.DataFrame:
    """paper_dir の JSON を読み、累計つきの表を返す（include_cores は build_paper_weekly_trend）。"""
    return build_paper_weekly_trend(load_paper_weekly_reports(paper_dir), include_cores)


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.6f}"
    return str(value)


def format_paper_weekly_markdown(df: pd.DataFrame) -> str:
    """表を Markdown の表の文字列にする（行が無ければ「データなし」。float は小数6桁）。"""
    return format_markdown_table(df, _cell)
