"""指数の流れの戦略の長い期間のバックテストの結果の JSON を表にする（#3094）。

週の段が results/backtest/index_strategies/YYYY-MM-DD.json に書いた dict を受け取り、
戦略ごと・レバレッジごと・判定の組ごとの表（DataFrame）を返す。読むだけで、何も書かない。
JSON の形は src/backtest/index_strategies_report.py が決める（reporting から backtest は
import しないので、欄の名前はここに写す）。
"""

import json
import os
from typing import Any, Callable, Optional

import pandas as pd

from src.reporting.markdown_table import format_markdown_table, null_cell
from src.utils.logger import get_logger

logger = get_logger(__name__)

STAT_KEYS = ("cagr", "max_drawdown", "max_recovery_days", "calmar")
PERIOD_KEYS = ("peak", "trough", "recovered")
STRATEGY_COLUMNS = ("strategy",) + STAT_KEYS + PERIOD_KEYS
LEVERAGE_VARIANTS = ("regime", "regime_atr_stop")
LEVERAGE_STAT_KEYS = ("cagr", "max_drawdown", "calmar")
LEVERAGE_COLUMNS = ("leverage",) + tuple(
    f"{variant}_{key}" for variant in LEVERAGE_VARIANTS for key in LEVERAGE_STAT_KEYS
)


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
    """regime_leverage_sweep のレバレッジごとに、損切り無しと有りの年率・落ち込み・Calmar の表。"""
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


TABLE_BUILDERS: dict[str, Callable[[dict[str, Any]], pd.DataFrame]] = {
    "strategies": build_strategies_table,
    "leverage": build_leverage_table,
    "variants": build_variants_table,
}


def build_index_strategies_table(report: dict[str, Any], table: str) -> pd.DataFrame:
    """table（strategies・leverage・variants）の表を返す。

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
