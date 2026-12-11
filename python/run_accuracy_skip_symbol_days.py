"""
採点のまだデータなしの行を予想ごとにまとめた表を出すスクリプト（#3043。CLI ラッパー）

results/accuracy_skips の1日・1 model_name ごとの JSON を読み、no_future_rows の行を
model_name・market・symbol・predicted_at ごとに載った日数・最初と最後の日・最後の last_bar_date の
表にして CSV か Markdown で出す。読むだけで、DB にもファイルにも書かない（--output を渡したときだけ書く）。
"""

import argparse
import sys

from src.prediction.accuracy_skip_record import get_accuracy_skip_record_dir
from src.reporting.accuracy_skip_symbol_days import (
    format_accuracy_skip_symbol_days_csv,
    format_accuracy_skip_symbol_days_markdown,
    load_accuracy_skip_symbol_days,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="採点のまだデータなしの行を予想ごとに表にする")
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="採点で飛ばした理由の記録の置き場（省略時は results/accuracy_skips）",
    )
    parser.add_argument(
        "--model", type=str, default=None, help="この model_name だけ出す（例: production）"
    )
    parser.add_argument("--tail", type=int, default=None, help="直近 N 日の記録だけ読む")
    parser.add_argument("--format", choices=["csv", "markdown"], default="markdown")
    parser.add_argument("--output", type=str, default=None, help="書き出す先（省略時は標準出力）")
    return parser.parse_args()


def main():
    args = parse_args()
    record_dir = args.dir or get_accuracy_skip_record_dir()
    df = load_accuracy_skip_symbol_days(record_dir, model_name=args.model, tail=args.tail)

    text = (
        format_accuracy_skip_symbol_days_csv(df)
        if args.format == "csv"
        else format_accuracy_skip_symbol_days_markdown(df) + "\n"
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
        logger.critical(f"採点のまだデータなしの行の表の作成に失敗しました: {e}", exc_info=True)
        sys.exit(1)
