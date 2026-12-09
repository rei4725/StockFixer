"""
決算日の取り直しの記録の流れの表を出すスクリプト（#2910。CLI ラッパー）

results/earnings_calendar の回ごとの JSON を読み、対象・書けた数・取れなかった数・落ちた数・
その銘柄・段ごとの失敗の文を1回1行の表にし、CSV か Markdown で出す。読むだけで、
DB にもファイルにも書かない（--output を渡したときだけそのファイルに書く）。本番のジョブには
組み込まない。
"""

import argparse
import os
import sys

from src.reporting.earnings_calendar_trend import (
    format_earnings_calendar_csv,
    format_earnings_calendar_markdown,
    load_earnings_calendar_trend,
)
from src.utils.data_path_utils import get_results_dir
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="決算日の取り直しの記録の流れを表にする")
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="記録の置き場（省略時は results/earnings_calendar）",
    )
    parser.add_argument("--tail", type=int, default=None, help="直近 N 回だけ出す")
    parser.add_argument("--format", choices=["csv", "markdown"], default="markdown")
    parser.add_argument("--output", type=str, default=None, help="書き出す先（省略時は標準出力）")
    return parser.parse_args()


def main():
    args = parse_args()
    record_dir = args.dir or os.path.join(get_results_dir(), "earnings_calendar")
    df = load_earnings_calendar_trend(record_dir)
    if args.tail is not None:
        df = df.tail(args.tail).reset_index(drop=True)

    text = (
        format_earnings_calendar_csv(df)
        if args.format == "csv"
        else format_earnings_calendar_markdown(df) + "\n"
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
        logger.critical(f"決算日の取り直しの流れの表の作成に失敗しました: {e}", exc_info=True)
        sys.exit(1)
