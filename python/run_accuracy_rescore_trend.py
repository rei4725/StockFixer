"""
採点の付け直しで直した件数と基準の足が合わない件数の流れの表を出すスクリプト（#2911。CLI ラッパー）

results/accuracy_rescore の1日・1 model_name ごとの JSON を読み、日・model_name ごとに1行の表にし、
CSV か Markdown で出す。読むだけで、DB にもファイルにも書かない（--output を渡したときだけそのファイルに書く）。
"""

import argparse
import sys

from src.prediction.accuracy_rescore_record import get_accuracy_rescore_record_dir
from src.reporting.accuracy_rescore_trend import (
    format_accuracy_rescore_csv,
    format_accuracy_rescore_markdown,
    load_accuracy_rescore_trend,
)
from src.reporting.accuracy_skip_trend import tail_days
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="採点の付け直しで直した件数と基準の足が合わない件数の流れを表にする"
    )
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="採点の付け直しの記録の置き場（省略時は results/accuracy_rescore）",
    )
    parser.add_argument(
        "--model", type=str, default=None, help="この model_name だけ出す（例: unified）"
    )
    parser.add_argument("--tail", type=int, default=None, help="直近 N 日だけ出す")
    parser.add_argument("--format", choices=["csv", "markdown"], default="markdown")
    parser.add_argument("--output", type=str, default=None, help="書き出す先（省略時は標準出力）")
    return parser.parse_args()


def main():
    args = parse_args()
    record_dir = args.dir or get_accuracy_rescore_record_dir()
    df = load_accuracy_rescore_trend(record_dir, model_name=args.model)
    if args.tail is not None:
        df = tail_days(df, args.tail)

    text = (
        format_accuracy_rescore_csv(df)
        if args.format == "csv"
        else format_accuracy_rescore_markdown(df) + "\n"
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
        logger.critical(f"採点の付け直しの流れの表の作成に失敗しました: {e}", exc_info=True)
        sys.exit(1)
