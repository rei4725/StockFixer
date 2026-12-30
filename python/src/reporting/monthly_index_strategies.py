"""月報の「指数の流れの戦略のバックテスト」の節（#3347）。

週の段が results/backtest/index_strategies/YYYY-MM-DD.json に書く戦略ごとの年率・最大の落ち込み・
戻るまでの日数・Calmar は、手で流す run_index_strategies_summary.py でしか読めなかった。対象の月の
末日以前の日付でいちばん新しい結果を読み、reporting/index_strategies_summary.py の
build_strategies_table の表をそのまま節にする。値は変えない。置き場は合成ルートが渡す（reporting
から backtest は import しないので、フォルダの名前の正本 RESULTS_SUBDIR はここに写さない）。
monthly_report_trend.py は知らない節を読み飛ばすので、月報の読み返しの値は変わらない。
結果に params があれば計算の値の1行を、regime_leverage_sweep があれば build_leverage_table の
レバレッジごとの表を足す（#3712。無い古い結果では足さない）。その後ろに、allocation_ratio_sweep が
あれば build_allocation_ratio_table の表を、yearly_returns があれば build_yearly_table の表を足す（#3732）。
頭の行には結果のファイルに書かれた code_version を出し、無い古い結果は版の記録なしと書く（#3933）。
"""

from __future__ import annotations

import calendar
import os
import re
from typing import Any, Optional

from src.reporting.index_strategies_summary import (
    build_allocation_ratio_table,
    build_leverage_table,
    build_strategies_table,
    build_yearly_table,
    format_index_strategies_markdown,
    load_index_strategies_report,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

INDEX_STRATEGIES_SECTION = "## 指数の流れの戦略のバックテスト"
_NO_DATA = "データなし"
_FAILED = "取得失敗"
_FILE_PATTERN = re.compile(r"^(\d{4}-\d{2}-\d{2})\.json$")
_PARAMS_PREFIX = "計算の値: "
_LEVERAGE_TITLE = "レバレッジごとの regime の成績:"
_ALLOCATION_TITLE = "TQQQ の割合ごとの成績:"
_YEARLY_TITLE = "暦の年ごとの騰落:"
_CODE_VERSION_PREFIX = "、コードの版: "
_NO_CODE_VERSION = "版の記録なし（版を残す前のコードの結果）"


def _month_end(target_month: str) -> str:
    """target_month（YYYY-MM）の末日（YYYY-MM-DD）。"""
    year, month = (int(part) for part in target_month.split("-"))
    return f"{target_month}-{calendar.monthrange(year, month)[1]:02d}"


def _latest_file_date(result_dir: str, month_end: str) -> Optional[str]:
    """month_end 以前の日付の結果のファイルのうち、いちばん新しい日付（無ければ None）。"""
    if not os.path.isdir(result_dir):
        return None
    dates = [
        match.group(1)
        for match in (_FILE_PATTERN.match(name) for name in os.listdir(result_dir))
        if match and match.group(1) <= month_end
    ]
    return max(dates) if dates else None


def index_strategies_lines(result_dir: Optional[str], target_month: str) -> list[str]:
    """target_month（YYYY-MM）の末日以前でいちばん新しい結果の表の節の行を返す。

    置き場が None・その月の末日以前のファイルが無いときは「データなし」、読みが落ちたときは
    logger.error と「取得失敗」の1行にする（月報の保存は止めない）。
    """
    lines = [INDEX_STRATEGIES_SECTION, ""]
    if result_dir is None:
        return lines + [_NO_DATA, ""]
    try:
        file_date = _latest_file_date(result_dir, _month_end(target_month))
        if file_date is None:
            return lines + [_NO_DATA, ""]
        report = load_index_strategies_report(os.path.join(result_dir, f"{file_date}.json"))
        if report is None:
            return lines + [_NO_DATA, ""]
        period = report.get("period") or {}
        table = format_index_strategies_markdown(build_strategies_table(report))
        params_lines = _params_lines(report)
        extra_lines = (
            _leverage_lines(report) + _allocation_ratio_lines(report) + _yearly_lines(report)
        )
    except Exception as e:
        logger.error("指数の流れの戦略の結果の読み込み失敗: %s", e, exc_info=True)
        return lines + [_FAILED, ""]
    period_line = (
        f"結果のファイル: {file_date}（期間 {period.get('start')}〜{period.get('end')}）"
        + _code_version_text(report)
    )
    return lines + [period_line, *params_lines, "", *table.split("\n"), "", *extra_lines]


def _code_version_text(report: dict[str, Any]) -> str:
    """頭の行に足す、結果のファイルに書かれたコードの版（#3933）。

    reporting は backtest を import しないので今の版とは比べず、書かれた版を出すだけにする。
    版の無い・空の古い結果は、版を残す前のコードの結果である旨を書く。
    """
    code_version = report.get("code_version")
    if code_version is None or code_version == "":
        return _CODE_VERSION_PREFIX + _NO_CODE_VERSION
    return f"{_CODE_VERSION_PREFIX}{code_version}"


def _params_lines(report: dict[str, Any]) -> list[str]:
    """params があれば鍵と値の1行（#3712）。無い・空の古い結果では行を足さない。"""
    params = report.get("params")
    if not isinstance(params, dict) or not params:
        return []
    return [_PARAMS_PREFIX + ", ".join(f"{key}={value}" for key, value in params.items())]


def _leverage_lines(report: dict[str, Any]) -> list[str]:
    """regime_leverage_sweep があれば見出しと build_leverage_table の表（#3712）。無ければ足さない。"""
    if not report.get("regime_leverage_sweep"):
        return []
    table = format_index_strategies_markdown(build_leverage_table(report))
    return [_LEVERAGE_TITLE, "", *table.split("\n"), ""]


def _allocation_ratio_lines(report: dict[str, Any]) -> list[str]:
    """allocation_ratio_sweep があれば見出しと build_allocation_ratio_table の表（#3732）。
    無い・空の古い結果では足さない。"""
    if not report.get("allocation_ratio_sweep"):
        return []
    table = format_index_strategies_markdown(build_allocation_ratio_table(report))
    return [_ALLOCATION_TITLE, "", *table.split("\n"), ""]


def _yearly_lines(report: dict[str, Any]) -> list[str]:
    """yearly_returns があれば見出しと build_yearly_table の表（#3732）。無い・空では足さない。"""
    if not report.get("yearly_returns"):
        return []
    table = format_index_strategies_markdown(build_yearly_table(report))
    return [_YEARLY_TITLE, "", *table.split("\n"), ""]
