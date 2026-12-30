"""指数の流れの戦略の長い期間のバックテストの結果の JSON を表にする（#3094）。

週の段が results/backtest/index_strategies/YYYY-MM-DD.json に書いた dict を受け取り、
戦略ごと・レバレッジごと・判定の組ごとの表（DataFrame）を返す。読むだけで、何も書かない。
JSON の形は src/backtest/index_strategies_report.py が決める（reporting から backtest は
import しないので、欄の名前はここに写す）。
"""

import json
import os
import re
from typing import Any, Callable, Optional

import pandas as pd

from src.reporting.json_reports import read_named_json_files
from src.reporting.markdown_table import format_markdown_table, null_cell
from src.utils.logger import get_logger

logger = get_logger(__name__)

STAT_KEYS = ("cagr", "max_drawdown", "max_recovery_days", "calmar")
PERIOD_KEYS = ("peak", "trough", "recovered")
STRATEGY_COLUMNS = ("strategy",) + STAT_KEYS + PERIOD_KEYS
LEVERAGE_VARIANTS = ("regime", "regime_atr_stop")
LEVERAGE_STAT_KEYS = ("cagr", "max_drawdown", "calmar", "max_recovery_days")
LEVERAGE_COLUMNS = ("leverage",) + tuple(
    f"{variant}_{key}" for variant in LEVERAGE_VARIANTS for key in LEVERAGE_STAT_KEYS
)
# index_strategies_report.STRATEGY_KEYS の写し（reporting から backtest は import しない）
STRATEGY_KEYS = (
    "allocation",
    "regime",
    "regime_atr_stop",
    "buy_and_hold_qqq",
    "buy_and_hold_spy",
)
YEARLY_COLUMNS = ("year",) + STRATEGY_KEYS
# index_strategies_report.allocation_ratio_sweep の行の欄の写し（#3711）
ALLOCATION_RATIO_COLUMNS = (
    "lev_ratio",
    "rebalance_days",
    "cagr",
    "max_drawdown",
    "calmar",
    "max_recovery_days",
)
# index_strategies_report.regime_exposure_stats の行の欄の写し（#3158）
EXPOSURE_COLUMNS = ("speed", "exposure", "entries", "exits", "avg_holding_days")
# index_strategies_report.tail_returns の鍵の写し（#3221）
TAIL_KEYS = ("worst_day", "worst_day_date", "worst_5day")
TAIL_COLUMNS = ("leverage",) + tuple(
    f"{variant}_{key}" for variant in LEVERAGE_VARIANTS for key in TAIL_KEYS
)
# index_strategies_report.regime_atr_stop_exits の鍵の写し（#3238）
STOP_EXITS_COLUMNS = (
    "atr_mult",
    "entries",
    "stop_exits",
    "regime_exits",
    "same_day_reentries",
    "exposure",
)
# 結果のファイルを日付ごとに並べる表の、params_<鍵> の前の列（#3657）
RUNS_BASE_COLUMNS = (
    "as_of",
    "period_start",
    "period_end",
    "trading_days",
    # 結果を書いたコードの版（#3930）。版を残す前のファイルは空
    "code_version",
    "strategy",
) + STAT_KEYS
_REPORT_NAME = re.compile(r"^(\d{4}-\d{2}-\d{2})\.json$")


def build_strategies_table(report: dict[str, Any]) -> pd.DataFrame:
    """戦略ごとの年率・最大の落ち込み・戻るまでの日数・Calmar と、最大の落ち込みの日付の表。"""
    strategies = report.get("strategies") or {}
    periods = report.get("max_drawdown_period") or {}
    rows = []
    for name, stats in strategies.items():
        period = periods.get(name) or {}
        row: dict[str, Any] = {"strategy": name}
        row.update({key: (stats or {}).get(key) for key in STAT_KEYS})
        row.update({key: period.get(key) for key in PERIOD_KEYS})
        rows.append(row)
    return pd.DataFrame(rows, columns=list(STRATEGY_COLUMNS))


def build_leverage_table(report: dict[str, Any]) -> pd.DataFrame:
    """regime_leverage_sweep のレバレッジごとに、損切り無しと有りの年率・落ち込み・Calmar・
    戻るまでの日数の表。"""
    rows = []
    for entry in report.get("regime_leverage_sweep") or []:
        row: dict[str, Any] = {"leverage": entry.get("leverage")}
        for variant in LEVERAGE_VARIANTS:
            stats = entry.get(variant) or {}
            row.update({f"{variant}_{key}": stats.get(key) for key in LEVERAGE_STAT_KEYS})
        rows.append(row)
    return pd.DataFrame(rows, columns=list(LEVERAGE_COLUMNS))


def build_variants_table(report: dict[str, Any]) -> pd.DataFrame:
    """regime_variant_sweep の組ごとの表（JSON の行の欄をそのまま列にする）。"""
    return pd.DataFrame(report.get("regime_variant_sweep") or [])


def build_yearly_table(report: dict[str, Any]) -> pd.DataFrame:
    """yearly_returns の暦の年ごと（行）に、戦略ごと（列）の騰落率の表。無い年・戦略は欠け。"""
    yearly = report.get("yearly_returns") or {}
    years = sorted({year for returns in yearly.values() for year in (returns or {})})
    rows = []
    for year in years:
        row: dict[str, Any] = {"year": year}
        row.update({key: (yearly.get(key) or {}).get(year) for key in STRATEGY_KEYS})
        rows.append(row)
    return pd.DataFrame(rows, columns=list(YEARLY_COLUMNS))


def build_allocation_ratio_table(report: dict[str, Any]) -> pd.DataFrame:
    """allocation_ratio_sweep の TQQQ の割合ごと（行）の、年率・最大の落ち込み・Calmar・
    戻るまでの日数の表。行の並びは JSON のまま。鍵の無い古い結果では列だけの空の表（#3711）。"""
    rows = [
        {key: (entry or {}).get(key) for key in ALLOCATION_RATIO_COLUMNS}
        for entry in report.get("allocation_ratio_sweep") or []
    ]
    return pd.DataFrame(rows, columns=list(ALLOCATION_RATIO_COLUMNS))


def build_exposure_table(report: dict[str, Any]) -> pd.DataFrame:
    """regime_exposure_stats の判定の速さごと（行）の、持った日の割合・入った回の数・出た回の数・
    平均の保有日数の表。鍵の無い古い結果では列だけの空の表（#3158）。"""
    rows = [
        {key: (entry or {}).get(key) for key in EXPOSURE_COLUMNS}
        for entry in report.get("regime_exposure_stats") or []
    ]
    return pd.DataFrame(rows, columns=list(EXPOSURE_COLUMNS))


def build_tail_table(report: dict[str, Any]) -> pd.DataFrame:
    """regime_tail_returns のレバレッジごとに、損切り無しと有りの最悪の1日・その日付・最悪の
    5営業日の騰落の表。鍵の無い古い結果では列だけの空の表（#3221）。"""
    rows = []
    for entry in report.get("regime_tail_returns") or []:
        row: dict[str, Any] = {"leverage": (entry or {}).get("leverage")}
        for variant in LEVERAGE_VARIANTS:
            tail = (entry or {}).get(variant) or {}
            row.update({f"{variant}_{key}": tail.get(key) for key in TAIL_KEYS})
        rows.append(row)
    return pd.DataFrame(rows, columns=list(TAIL_COLUMNS))


def build_stop_exits_table(report: dict[str, Any]) -> pd.DataFrame:
    """regime_atr_stop_exits の、損切りつきの形の入った回・損切りで出た回・流れの転換で出た回・
    同じ日の入り直し・持った日の割合の1行の表。鍵の無い古い結果では列だけの空の表（#3238）。"""
    entry = report.get("regime_atr_stop_exits")
    rows = [{key: entry.get(key) for key in STOP_EXITS_COLUMNS}] if entry else []
    return pd.DataFrame(rows, columns=list(STOP_EXITS_COLUMNS))


TABLE_BUILDERS: dict[str, Callable[[dict[str, Any]], pd.DataFrame]] = {
    "strategies": build_strategies_table,
    "leverage": build_leverage_table,
    "variants": build_variants_table,
    "yearly": build_yearly_table,
    "allocation_ratio": build_allocation_ratio_table,
    "exposure": build_exposure_table,
    "tail": build_tail_table,
    "stop_exits": build_stop_exits_table,
}


def build_index_strategies_table(report: dict[str, Any], table: str) -> pd.DataFrame:
    """table（strategies・leverage・variants・yearly・allocation_ratio・exposure・tail・
    stop_exits）の表を返す。

    Raises:
        ValueError: table が知らない名前のとき
    """
    builder = TABLE_BUILDERS.get(table)
    if builder is None:
        raise ValueError(f"知らない表の名前: {table}")
    return builder(report)


def format_index_strategies_markdown(df: pd.DataFrame) -> str:
    """表を Markdown にする（欠けは null。行が無ければ「データなし」）。"""
    return format_markdown_table(df, null_cell)


def _run_params(report: dict[str, Any]) -> dict[str, Any]:
    params = report.get("params")
    return {str(k): v for k, v in params.items()} if isinstance(params, dict) else {}


def _scalar_or_none(value: Any) -> Any:
    return value if isinstance(value, (str, int, float, bool)) else None


def build_index_strategies_runs_table(records: list[tuple[str, dict[str, Any]]]) -> pd.DataFrame:
    """(ファイルの日付, report) の並びから、日付の順・戦略の順にファイルと戦略ごと1行の表（#3657）。

    params_<鍵> の列は、日付の順に読んで初めて出た鍵の順に足し、無い鍵は空（None）にする。
    """
    ordered = sorted(records, key=lambda r: r[0])
    keys: list[str] = []
    for _, report in ordered:
        keys += [key for key in _run_params(report) if key not in keys]
    rows: list[dict[str, Any]] = []
    for as_of, report in ordered:
        period = report.get("period")
        period = period if isinstance(period, dict) else {}
        params = _run_params(report)
        strategies = report.get("strategies")
        for name, stats in (strategies if isinstance(strategies, dict) else {}).items():
            stats = stats if isinstance(stats, dict) else {}
            row: dict[str, Any] = {
                "as_of": as_of,
                "period_start": period.get("start"),
                "period_end": period.get("end"),
                "trading_days": period.get("trading_days"),
                "code_version": _scalar_or_none(report.get("code_version")),
                "strategy": name,
            }
            row.update({key: stats.get(key) for key in STAT_KEYS})
            row.update({f"params_{key}": _scalar_or_none(params.get(key)) for key in keys})
            rows.append(row)
    columns = list(RUNS_BASE_COLUMNS) + [f"params_{key}" for key in keys]
    # 欠けが混じっても 504 が 504.0 にならないよう、値の形をそのまま持つ object の列にする
    return pd.DataFrame(rows, columns=columns, dtype=object)


def read_index_strategies_reports(directory: str) -> list[tuple[str, dict[str, Any]]]:
    """directory の YYYY-MM-DD.json を日付の順に全部読む。読めない・壊れたものは警告して飛ばす。"""
    return sorted(
        read_named_json_files(directory, _REPORT_NAME, "指数の流れの戦略の結果", logger),
        key=lambda r: r[0],
    )


def load_index_strategies_report(path: str) -> Optional[dict[str, Any]]:
    """結果の JSON を読んで dict を返す（ファイルが無ければ None）。"""
    if not os.path.isfile(path):
        logger.info("指数の流れの戦略の結果のファイルが無い: %s", path)
        return None
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"結果のファイルの中身が dict ではない: {path}")
    return data
