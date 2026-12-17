"""
16:30 のルールの買いの明細の表を出すスクリプト（#3518。CLI ラッパー）

results/orders/rule（16:30）の日ごとの JSON の placed_buy_symbols を読み、出した買い1件1行の表か、
日ごとの要約（件数・予算の上限で削った件数・株数の和）を CSV か Markdown で出す。
読むだけで、DB にもファイルにも書かない（--output を渡したときだけそのファイルに書く）。
"""

import argparse
import os
import sys

from src.reporting.rule_placed_buy_trend import (
    build_placed_buy_rows,
    build_placed_buy_summary,
    format_placed_buy_csv,
    format_placed_buy_markdown,
    load_placed_buy_days,
    tail_days,
)
from src.utils.data_path_utils import get_results_dir
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="16:30 のルールの買いの明細を表にする")
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="16:30 のルールの道の記録の置き場（省略時は results/orders/rule）",
    )
    parser.add_argument(
        "--table",
        choices=["rows", "summary"],
        default="rows",
        help="rows は出した買い1件1行、summary は日ごとの件数と株数の和",
    )
    parser.add_argument("--tail", type=int, default=None, help="直近 N 日の記録だけ使う")
    parser.add_argument("--format", choices=["csv", "markdown"], default="markdown")
    parser.add_argument("--output", type=str, default=None, help="書き出す先（省略時は標準出力）")
    return parser.parse_args()


def main():
    args = parse_args()
    rule_dir = args.dir or os.path.join(get_results_dir(), "orders", "rule")
    days = tail_days(load_placed_buy_days(rule_dir), args.tail)
    df = build_placed_buy_summary(days) if args.table == "summary" else build_placed_buy_rows(days)

    text = (
        format_placed_buy_csv(df) if args.format == "csv" else format_placed_buy_markdown(df) + "\n"
    )
    if args.output:
        with open(args.output, "w", encoding="utf-8", newline="") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.critical(f"ルールの買いの明細の表の作成に失敗しました: {e}", exc_info=True)
        sys.exit(1)
