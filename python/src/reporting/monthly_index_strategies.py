"""月報の「指数の流れの戦略のバックテスト」の節（#3347）。

週の段が results/backtest/index_strategies/YYYY-MM-DD.json に書く戦略ごとの年率・最大の落ち込み・
戻るまでの日数・Calmar は、手で流す run_index_strategies_summary.py でしか読めなかった。対象の月の
末日以前の日付でいちばん新しい結果を読み、reporting/index_strategies_summary.py の
build_strategies_table の表をそのまま節にする。値は変えない。置き場は合成ルートが渡す（reporting
から backtest は import しないので、フォルダの名前の正本 RESULTS_SUBDIR はここに写さない）。
monthly_report_trend.py は知らない節を読み飛ばすので、月報の読み返しの値は変わらない。
"""

from __future__ import annotations

import calendar
import os
import re
from typing import Optional

from src.reporting.index_strategies_summary import (
    build_strategies_table,
    format_index_strategies_markdown,
    load_index_strategies_report,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

INDEX_STRATEGIES_SECTION = "## 指数の流れの戦略のバックテスト"
_NO_DATA = "データなし"
_FAILED = "取得失敗"
_FILE_PATTERN = re.compile(r"^(\d{4}-\d{2}-\d{2})\.json$")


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
    except Exception as e:
        logger.error("指数の流れの戦略の結果の読み込み失敗: %s", e, exc_info=True)
        return lines + [_FAILED, ""]
    period_line = f"結果のファイル: {file_date}（期間 {period.get('start')}〜{period.get('end')}）"
    return lines + [period_line, "", *table.split("\n"), ""]
