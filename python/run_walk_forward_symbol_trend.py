"""
週の Walk-Forward の銘柄ごとの勝ち負けの表を出すスクリプト（#2352。CLI ラッパー）

results/backtest/walk_forward_reports の wf_summary_*.csv を全部読み、次のどちらかの表を
CSV か Markdown で出す。
- streaks: 銘柄ごとに、負けの続いた回の数と直近 N 回（--recent-n）の平均
- positive: 回と市場ごとに、total_return が正の銘柄の割合
読むだけで、DB にもファイルにも書かない（--output を渡したときだけそのファイルに書く）。
"""

import argparse
import os
import sys

from src.reporting.walk_forward_symbol_trend import (
    DEFAULT_RECENT_N,
    format_table_csv,
    format_table_markdown,
    load_positive_share,
    load_symbol_streaks,
)
from src.utils.data_path_utils import get_results_dir
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="週の Walk-Forward の銘柄ごとの勝ち負けを表にする")
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="wf_summary の置き場（省略時は results/backtest/walk_forward_reports）",
    )
    parser.add_argument(
        "--view",
        choices=["streaks", "positive"],
        default="streaks",
        help="streaks は銘柄ごとの表、positive は回と市場ごとの正の割合の表",
    )
    parser.add_argument(
        "--recent-n",
        type=int,
        default=DEFAULT_RECENT_N,
        help=f"streaks の表で平均に使う直近の回の数（省略時は {DEFAULT_RECENT_N}）",
    )
    parser.add_argument("--format", choices=["csv", "markdown"], default="markdown")
    parser.add_argument("--output", type=str, default=None, help="書き出す先（省略時は標準出力）")
    return parser.parse_args()


def main():
    args = parse_args()
    report_dir = args.dir or os.path.join(get_results_dir(), "backtest", "walk_forward_reports")
    if args.view == "positive":
        df = load_positive_share(report_dir)
    else:
        df = load_symbol_streaks(report_dir, recent_n=args.recent_n)

    text = format_table_csv(df) if args.format == "csv" else format_table_markdown(df) + "\n"
    if args.output:
        with open(args.output, "w", encoding="utf-8", newline="") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.critical(f"Walk-Forward の銘柄ごとの表の作成に失敗しました: {e}", exc_info=True)
        sys.exit(1)
