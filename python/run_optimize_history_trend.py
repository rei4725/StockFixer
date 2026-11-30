"""
週の最適化の回ごとの最良の行の表を出すスクリプト（#2352。CLI ラッパー）

results/optimize/<market>_<symbol>/optimize_*.csv を全部読み、銘柄と回ごとに最良の行を1行にし、
直前の回から閾値が変わったかの列を足した表を CSV か Markdown で出す。
読むだけで、DB にもファイルにも書かない（--output を渡したときだけそのファイルに書く）。
"""

import argparse
import os
import sys

from src.reporting.optimize_history_trend import (
    DEFAULT_SORT_BY,
    format_optimize_history_trend_csv,
    format_optimize_history_trend_markdown,
    load_optimize_history_trend,
)
from src.utils.data_path_utils import get_results_dir
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="週の最適化の回ごとの最良の行を表にする")
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="最適化の結果の置き場（省略時は results/optimize）",
    )
    parser.add_argument(
        "--sort-by",
        type=str,
        default=DEFAULT_SORT_BY,
        help=f"最良の行を選ぶ指標の列（省略時は {DEFAULT_SORT_BY}）",
    )
    parser.add_argument("--format", choices=["csv", "markdown"], default="markdown")
    parser.add_argument("--output", type=str, default=None, help="書き出す先（省略時は標準出力）")
    return parser.parse_args()


def main():
    args = parse_args()
    optimize_dir = args.dir or os.path.join(get_results_dir(), "optimize")
    df = load_optimize_history_trend(optimize_dir, sort_by=args.sort_by)

    if args.format == "csv":
        text = format_optimize_history_trend_csv(df)
    else:
        text = format_optimize_history_trend_markdown(df) + "\n"
    if args.output:
        with open(args.output, "w", encoding="utf-8", newline="") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.critical(f"最適化の回ごとの表の作成に失敗しました: {e}", exc_info=True)
        sys.exit(1)
