"""
予想の回ごとのクリップと0埋めの数の流れの表を出すスクリプト（#2460。CLI ラッパー）

results/prediction_run_stats の回ごとの JSON を読み、日・label・市場・horizon ごとに1行の表にし、
CSV か Markdown で出す。読むだけで、DB にもファイルにも書かない（--output を渡したときだけそのファイルに書く）。
"""

import argparse
import sys

from src.prediction.prediction_run_stats_record import get_run_stats_record_dir
from src.reporting.prediction_run_stats_trend import (
    format_run_stats_csv,
    format_run_stats_markdown,
    load_run_stats_trend,
    tail_days,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="予想の回ごとのクリップと0埋めの数の流れを表にする"
    )
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="予想の回の記録の置き場（省略時は results/prediction_run_stats）",
    )
    parser.add_argument(
        "--label", type=str, default=None, help="この回の名前だけ出す（例: unified）"
    )
    parser.add_argument("--tail", type=int, default=None, help="直近 N 日だけ出す")
    parser.add_argument("--format", choices=["csv", "markdown"], default="markdown")
    parser.add_argument("--output", type=str, default=None, help="書き出す先（省略時は標準出力）")
    return parser.parse_args()


def main():
    args = parse_args()
    record_dir = args.dir or get_run_stats_record_dir()
    df = load_run_stats_trend(record_dir, label=args.label)
    if args.tail is not None:
        df = tail_days(df, args.tail)

    text = (
        format_run_stats_csv(df) if args.format == "csv" else format_run_stats_markdown(df) + "\n"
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
        logger.critical(f"予想の回の流れの表の作成に失敗しました: {e}", exc_info=True)
        sys.exit(1)
