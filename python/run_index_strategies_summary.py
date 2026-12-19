"""
指数の流れの戦略の長い期間のバックテストの結果を表にするスクリプト（#3094。CLI ラッパー）

週の段が書いた results/backtest/index_strategies/YYYY-MM-DD.json を読み、戦略ごと
（strategies）・レバレッジごと（leverage）・判定の組ごと（variants）・暦の年ごと（yearly）の表を CSV か Markdown で
出す。既定はいちばん新しい日付のファイル。読むだけで、DB にも results にも書かない
（--output を渡したときだけそのファイルに書く）。ファイルが無ければ「データなし」を出す。
--runs を渡すと、--dir の YYYY-MM-DD.json を日付の順に全部読み、ファイルと戦略ごとに1行の
年率・最大の落ち込みと計算の値（params）の表を出す（#3657）。
"""

import argparse
import os
import sys
from typing import Optional

import pandas as pd

from src.backtest.index_strategies_report import RESULTS_SUBDIR, latest_report_date
from src.reporting.cli_output import write_cli_text
from src.reporting.index_strategies_summary import (
    TABLE_BUILDERS,
    build_index_strategies_runs_table,
    build_index_strategies_table,
    format_index_strategies_markdown,
    load_index_strategies_report,
    read_index_strategies_reports,
)
from src.utils.data_path_utils import get_results_dir
from src.utils.logger import get_logger

logger = get_logger(__name__)

NO_DATA = "データなし"


def parse_args():
    parser = argparse.ArgumentParser(
        description="指数の流れの戦略の長い期間のバックテストの結果を表にする"
    )
    parser.add_argument("--file", type=str, default=None, help="読む JSON（省略時は最新の日付）")
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="--file を省いたときに最新を探すフォルダ（省略時は results/backtest/index_strategies）",
    )
    parser.add_argument(
        "--runs",
        action="store_true",
        help="--dir の全部の日付を読み、ファイルと戦略ごとの表を出す（--file と --table は使わない）",
    )
    parser.add_argument("--table", choices=list(TABLE_BUILDERS), default="strategies")
    parser.add_argument("--format", choices=["csv", "markdown"], default="markdown")
    parser.add_argument("--output", type=str, default=None, help="書き出す先（省略時は標準出力）")
    return parser.parse_args()


def _default_dir(directory: Optional[str]) -> str:
    return directory or os.path.join(get_results_dir(), RESULTS_SUBDIR)


def _resolve_path(file: Optional[str], directory: Optional[str]) -> Optional[str]:
    if file:
        return file
    directory = _default_dir(directory)
    latest = latest_report_date(directory)
    return os.path.join(directory, f"{latest.isoformat()}.json") if latest else None


def _load_table(args: argparse.Namespace) -> Optional[pd.DataFrame]:
    if args.runs:
        directory = _default_dir(args.dir)
        records = read_index_strategies_reports(directory) if os.path.isdir(directory) else []
        return build_index_strategies_runs_table(records) if records else None
    path = _resolve_path(args.file, args.dir)
    report = load_index_strategies_report(path) if path else None
    return None if report is None else build_index_strategies_table(report, args.table)


def main():
    args = parse_args()
    df = _load_table(args)
    if df is None:
        text = NO_DATA + "\n"
    else:
        text = (
            df.to_csv(index=False)
            if args.format == "csv"
            else format_index_strategies_markdown(df) + "\n"
        )
    write_cli_text(text, args.output)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.critical(f"指数の流れの戦略の結果の表の作成に失敗しました: {e}", exc_info=True)
        sys.exit(1)
