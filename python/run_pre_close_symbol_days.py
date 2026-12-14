"""
引け前の評価の記録を銘柄ごとにまとめた表を出すスクリプト（#3305。CLI ラッパー）

results/pre_close_alerts の日ごとの JSON を読み、銘柄と型（alert_type）ごとに載った日数・最初と
最後の日・最後の日の含み益の率と予想との差の率・今の型が続いた日数の表にして、CSV か Markdown
で出す。読むだけで、DB にもファイルにも書かない（--output を渡したときだけ書く）。
"""

import argparse
import os
import sys

from src.reporting.pre_close_symbol_days import (
    format_pre_close_symbol_days_csv,
    format_pre_close_symbol_days_markdown,
    load_pre_close_symbol_days,
)
from src.utils.data_path_utils import get_results_dir
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="引け前の評価の記録を銘柄ごとに表にする")
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="記録の置き場（省略時は results/pre_close_alerts）",
    )
    parser.add_argument("--tail", type=int, default=None, help="直近 N 日の記録だけ読む")
    parser.add_argument("--format", choices=["csv", "markdown"], default="markdown")
    parser.add_argument("--output", type=str, default=None, help="書き出す先（省略時は標準出力）")
    return parser.parse_args()


def main():
    args = parse_args()
    record_dir = args.dir or os.path.join(get_results_dir(), "pre_close_alerts")
    df = load_pre_close_symbol_days(record_dir, tail=args.tail)

    text = (
        format_pre_close_symbol_days_csv(df)
        if args.format == "csv"
        else format_pre_close_symbol_days_markdown(df) + "\n"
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
        logger.critical(f"引け前の評価の銘柄ごとの表の作成に失敗しました: {e}", exc_info=True)
        sys.exit(1)
