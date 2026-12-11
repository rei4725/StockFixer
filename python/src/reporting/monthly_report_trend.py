"""results/monthly の月次レポートの Markdown を読み返し、月ごとに1行の流れの表を作る（#2025）。

書く側（reporting/monthly.py の save_monthly_report_to_file）は1か月1ファイルの Markdown で、
月をまたいだ流れを見るにはファイルを1つずつ開くしかなかった。ここでは読むだけで、
KPI・週次 Hit Rate・paper/real 乖離・ドリフト件数を月ごとに1行の表にする。
本番のジョブには組み込まない。

- 月によって書式が少し違う（Slippage の説明の行の有無、基準の物差しの節の有無）。
  知っている節の表の行と「閾値超過銘柄数」の行だけを拾い、ほかの行は読まない
- `N/A` と無い行は空にする
- 読めないファイル・月次レポートの形でないファイルは警告を出して飛ばす

市場ごとの節（Walk-Forward の市場ごとの内訳・市場別の的中率と基準）は、別の表
（月・節・市場ごとに1行、#2382）にする。列は見出しの名前で拾い、知らない列は飛ばす。
challenger の市場別の節は section を challenger_baseline として同じ表に入れる（#3062）。
"""

import glob
import os
import re

import pandas as pd

from src.reporting.markdown_table import format_markdown_table
from src.utils.logger import get_logger

logger = get_logger(__name__)

_TITLE_PREFIX = "# StockFixer 月次レポート"
_KPI_SECTION = "## KPI サマリー"
_WEEKLY_SECTION = "## 週次 Hit Rate トレンド"
_DIFF_SECTION = "## paper/real 乖離"
_DRIFT_SECTION = "## ドリフト状況"
_DRIFT_COUNT_PREFIX = "閾値超過銘柄数:"
_PAST_AVG_LABEL = re.compile(r"^過去 \d+ 週平均 Hit Rate$")

# (節, 表の行の名前) → 列の名前
_TABLE_FIELDS: dict[tuple[str, str], str] = {
    (_KPI_SECTION, "Net Return"): "net_return",
    (_KPI_SECTION, "Max Drawdown"): "max_drawdown",
    (_KPI_SECTION, "Sharpe Ratio"): "sharpe_ratio",
    (_KPI_SECTION, "Hit Rate"): "hit_rate",
    (_KPI_SECTION, "Avg Slippage"): "avg_slippage",
    (_KPI_SECTION, "集計銘柄数"): "symbol_count",
    (_KPI_SECTION, "WF スナップショット"): "wf_snapshot",
    (_WEEKLY_SECTION, "当週 Hit Rate"): "week_hit_rate",
    (_WEEKLY_SECTION, "ドリフト検知"): "drift_detected",
    (_DIFF_SECTION, "追跡件数"): "tracked_count",
    (_DIFF_SECTION, "比較可能件数"): "comparable_count",
    (_DIFF_SECTION, "Paper Slippage"): "paper_slippage",
}

TREND_COLUMNS: list[str] = [
    "month",
    "net_return",
    "max_drawdown",
    "sharpe_ratio",
    "hit_rate",
    "avg_slippage",
    "symbol_count",
    "wf_snapshot",
    "week_hit_rate",
    "past_avg_hit_rate",
    "drift_detected",
    "tracked_count",
    "comparable_count",
    "paper_slippage",
    "drift_symbol_count",
]

# 市場ごとの節（#2263・#1816）: 見出しの前方一致 → 表の section 列の値
_MARKET_SECTIONS: list[tuple[str, str]] = [
    ("## Walk-Forward の市場ごとの内訳", "wf"),
    ("## 市場別の的中率と基準", "baseline"),
    # challenger の影の予想の同じ物差しの節（#2617・#3062）
    ("## challenger の市場別の的中率と基準", "challenger_baseline"),
]

_BASELINE_HEADER_FIELDS: dict[str, str] = {
    "市場": "market",
    "件数": "count",
    "的中率": "hit_rate",
    "多数派の基準": "majority_baseline",
    "差": "hit_minus_majority",
    "rank_corr": "rank_corr",
    # #2381 で足された列。古い月報には無く、空になる
    "予想の上げ率": "predicted_up_rate",
}

# 節ごとの、表の見出しの名前 → 列の名前（知らない見出しは飛ばす）
_MARKET_HEADER_FIELDS: dict[str, dict[str, str]] = {
    "wf": {
        "市場": "market",
        "銘柄数": "symbol_count",
        "Net Return": "net_return",
        "Max Drawdown": "max_drawdown",
        "Sharpe Ratio": "sharpe_ratio",
    },
    "baseline": _BASELINE_HEADER_FIELDS,
    "challenger_baseline": _BASELINE_HEADER_FIELDS,
}

MARKET_TREND_COLUMNS: list[str] = [
    "month",
    "section",
    "market",
    "symbol_count",
    "net_return",
    "max_drawdown",
    "sharpe_ratio",
    "count",
    "hit_rate",
    "majority_baseline",
    "hit_minus_majority",
    "rank_corr",
    "predicted_up_rate",
]

_MONTH_PATTERN = re.compile(r"^(\d{4}-\d{2})_report\.md$")


def _clean(value: str) -> str:
    """セルの値を整える（N/A は空、太字の印は外す）。"""
    text = value.strip().replace("**", "").strip()
    if text == "N/A":
        return ""
    if text.startswith("YES"):
        return "YES"
    return text


def _section_of(line: str) -> str | None:
    if not line.startswith("## "):
        return None
    for section in (_KPI_SECTION, _WEEKLY_SECTION, _DIFF_SECTION, _DRIFT_SECTION):
        if line.startswith(section):
            return section
    return ""


def parse_monthly_report(text: str, month: str) -> dict[str, str] | None:
    """月次レポートの Markdown から1行分の値を取り出す（形が違えば None）。"""
    lines = text.splitlines()
    if not lines or not lines[0].startswith(_TITLE_PREFIX):
        return None
    row = {column: "" for column in TREND_COLUMNS}
    row["month"] = month
    section = ""
    for raw in lines:
        line = raw.strip()
        next_section = _section_of(line)
        if next_section is not None:
            section = next_section
            continue
        if section == _DRIFT_SECTION and line.startswith(_DRIFT_COUNT_PREFIX):
            row["drift_symbol_count"] = _clean(line[len(_DRIFT_COUNT_PREFIX) :])
            continue
        if not (line.startswith("|") and line.endswith("|")):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) != 2:
            continue
        label, value = cells
        if section == _WEEKLY_SECTION and _PAST_AVG_LABEL.match(label):
            row["past_avg_hit_rate"] = _clean(value)
            continue
        column = _TABLE_FIELDS.get((section, label))
        if column is not None:
            row[column] = _clean(value)
    return row


def parse_monthly_market_rows(text: str, month: str) -> list[dict[str, str]] | None:
    """月次レポートの市場ごとの節から、節・市場ごとの行を取り出す（形が違えば None）。

    列は見出しの行の名前で拾い、知らない列は飛ばし、無い列は空にする。
    節の無い古い月報は空のリストを返す。
    """
    lines = text.splitlines()
    if not lines or not lines[0].startswith(_TITLE_PREFIX):
        return None
    rows: list[dict[str, str]] = []
    section: str | None = None
    header: list[str] | None = None
    for raw in lines:
        line = raw.strip()
        if line.startswith("## "):
            section = _market_section_of(line)
            header = None
            continue
        if section is None or not (line.startswith("|") and line.endswith("|")):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if header is None:
            header = cells
            continue
        if all(set(cell) <= {"-", ":"} and cell for cell in cells):
            continue
        row = {column: "" for column in MARKET_TREND_COLUMNS}
        row["month"] = month
        row["section"] = section
        for name, value in zip(header, cells):
            column = _MARKET_HEADER_FIELDS[section].get(name)
            if column is not None:
                row[column] = _clean(value)
        if row["market"]:
            rows.append(row)
    return rows


def _market_section_of(line: str) -> str | None:
    for prefix, key in _MARKET_SECTIONS:
        if line.startswith(prefix):
            return key
    return None


def _read_monthly_texts(monthly_dir: str) -> list[tuple[str, str, str]]:
    """monthly_dir の YYYY-MM_report.md を (月, パス, 本文) で返す（読めないものは飛ばす）。"""
    texts: list[tuple[str, str, str]] = []
    for path in sorted(glob.glob(os.path.join(monthly_dir, "*_report.md"))):
        match = _MONTH_PATTERN.match(os.path.basename(path))
        if match is None:
            logger.warning("月次レポートの名前の形が違うため飛ばす: %s", path)
            continue
        try:
            with open(path, encoding="utf-8") as f:
                text = f.read()
        except (OSError, UnicodeDecodeError) as e:
            logger.warning("月次レポートを読めず飛ばす: %s (%s)", path, e)
            continue
        texts.append((match.group(1), path, text))
    return texts


def load_monthly_reports(monthly_dir: str) -> list[dict[str, str]]:
    """monthly_dir の YYYY-MM_report.md を月の順に読む（読めないものは飛ばす）。"""
    rows: list[dict[str, str]] = []
    for month, path, text in _read_monthly_texts(monthly_dir):
        row = parse_monthly_report(text, month)
        if row is None:
            logger.warning("月次レポートの形が違うため飛ばす: %s", path)
            continue
        rows.append(row)
    return rows


def load_monthly_market_rows(monthly_dir: str) -> list[dict[str, str]]:
    """monthly_dir の月次レポートから、月・節・市場ごとの行を月の順に読む。"""
    rows: list[dict[str, str]] = []
    for month, path, text in _read_monthly_texts(monthly_dir):
        market_rows = parse_monthly_market_rows(text, month)
        if market_rows is None:
            logger.warning("月次レポートの形が違うため飛ばす: %s", path)
            continue
        rows.extend(market_rows)
    return rows


def build_monthly_market_trend(rows: list[dict[str, str]]) -> pd.DataFrame:
    """月・節・市場ごとの行を月の順の表にする（同じ月の中は月報の順）。"""
    df = pd.DataFrame(rows, columns=MARKET_TREND_COLUMNS)
    return df.sort_values("month", kind="stable").reset_index(drop=True)


def load_monthly_market_trend(monthly_dir: str) -> pd.DataFrame:
    """monthly_dir の月次レポートを読み、月・節・市場ごとの表を返す。"""
    return build_monthly_market_trend(load_monthly_market_rows(monthly_dir))


def build_monthly_report_trend(rows: list[dict[str, str]]) -> pd.DataFrame:
    """月ごとの行を月の順の表にする。"""
    df = pd.DataFrame(rows, columns=TREND_COLUMNS)
    return df.sort_values("month", kind="stable").reset_index(drop=True)


def load_monthly_report_trend(monthly_dir: str) -> pd.DataFrame:
    """monthly_dir の月次レポートを読み、月ごとの表を返す。"""
    return build_monthly_report_trend(load_monthly_reports(monthly_dir))


def format_monthly_trend_markdown(df: pd.DataFrame) -> str:
    """表を Markdown の表の文字列にする（行が無ければ「データなし」）。"""
    return format_markdown_table(df, str)
