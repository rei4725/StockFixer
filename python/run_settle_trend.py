"""
紙の約定の回の記録の流れの表を出すスクリプト（#2909。CLI ラッパー）

results/settle の回ごとの JSON を読み、日付・回の時刻・件数の和・行き先ごとの件数・据え置いた銘柄・
例外の文を回ごとに1行の表にし、CSV か Markdown で出す。読むだけで、DB にもファイルにも書かない
（--output を渡したときだけそのファイルに書く）。本番のジョブには組み込まない。
"""

import argparse
import os
import sys

from src.reporting.settle_trend import (
    format_settle_csv,
    format_settle_markdown,
    load_settle_trend,
    tail_days,
)
from src.utils.data_path_utils import get_results_dir
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="紙の約定の回の記録の流れを表にする")
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="記録の置き場（省略時は results/settle）",
    )
    parser.add_argument("--tail", type=int, default=None, help="直近 N 日だけ出す")
    parser.add_argument("--format", choices=["csv", "markdown"], default="markdown")
    parser.add_argument("--output", type=str, default=None, help="書き出す先（省略時は標準出力）")
    return parser.parse_args()


def main():
    args = parse_args()
    record_dir = args.dir or os.path.join(get_results_dir(), "settle")
    df = load_settle_trend(record_dir)
    if args.tail is not None:
        df = tail_days(df, args.tail)

    text = format_settle_csv(df) if args.format == "csv" else format_settle_markdown(df) + "\n"
    if args.output:
        with open(args.output, "w", encoding="utf-8", newline="") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.critical(f"紙の約定の回の流れの表の作成に失敗しました: {e}", exc_info=True)
        sys.exit(1)
