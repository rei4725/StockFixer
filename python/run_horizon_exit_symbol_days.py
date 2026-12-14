"""
ホライズン決済の記録の銘柄の一覧を銘柄ごとにまとめた表を出すスクリプト（#3304。CLI ラッパー）

results/horizon_exit の1回の決済ごとの JSON を読み、failed・no_position・pending・zero_qty・
exited の銘柄を、種類・銘柄ごとに載った日数・回数・最初と最後の日の表にして CSV か Markdown で
出す。読むだけで、DB にもファイルにも書かない（--output を渡したときだけ書く）。
"""

import argparse
import sys

from src.orchestration.jobs.horizon_exit_record import get_horizon_exit_record_dir
from src.reporting.horizon_exit_symbol_days import (
    format_horizon_exit_symbol_days_csv,
    format_horizon_exit_symbol_days_markdown,
    load_horizon_exit_symbol_days,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="ホライズン決済の記録の銘柄の一覧を銘柄ごとに表にする"
    )
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="ホライズン決済の内訳の記録の置き場（省略時は results/horizon_exit）",
    )
    parser.add_argument("--tail", type=int, default=None, help="直近 N 日の記録だけ読む")
    parser.add_argument("--format", choices=["csv", "markdown"], default="markdown")
    parser.add_argument("--output", type=str, default=None, help="書き出す先（省略時は標準出力）")
    return parser.parse_args()


def main():
    args = parse_args()
    record_dir = args.dir or get_horizon_exit_record_dir()
    df = load_horizon_exit_symbol_days(record_dir, tail=args.tail)

    text = (
        format_horizon_exit_symbol_days_csv(df)
        if args.format == "csv"
        else format_horizon_exit_symbol_days_markdown(df) + "\n"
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
        logger.critical(
            f"ホライズン決済の記録の銘柄ごとの表の作成に失敗しました: {e}", exc_info=True
        )
        sys.exit(1)
