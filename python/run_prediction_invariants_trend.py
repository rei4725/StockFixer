"""
出力 invariant の日次の記録の流れの表を出すスクリプト（#2458。CLI ラッパー）

results/prediction_invariants の日ごとの JSON を読み、違反の ID・銘柄の数・市場ごとの上げの割合などを
日ごとに1行の表にし、CSV か Markdown で出す。読むだけで、DB にもファイルにも書かない
（--output を渡したときだけそのファイルに書く）。本番のジョブには組み込まない。
"""

import argparse
import os
import sys

from src.reporting.prediction_invariants_trend import (
    format_prediction_invariants_csv,
    format_prediction_invariants_markdown,
    load_prediction_invariants_trend,
)
from src.utils.data_path_utils import get_results_dir
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="出力 invariant の日次の記録の流れを表にする")
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="記録の置き場（省略時は results/prediction_invariants）",
    )
    parser.add_argument("--tail", type=int, default=None, help="直近 N 日だけ出す")
    parser.add_argument("--format", choices=["csv", "markdown"], default="markdown")
    parser.add_argument("--output", type=str, default=None, help="書き出す先（省略時は標準出力）")
    return parser.parse_args()


def main():
    args = parse_args()
    record_dir = args.dir or os.path.join(get_results_dir(), "prediction_invariants")
    df = load_prediction_invariants_trend(record_dir)
    if args.tail is not None:
        df = df.tail(args.tail).reset_index(drop=True)

    text = (
        format_prediction_invariants_csv(df)
        if args.format == "csv"
        else format_prediction_invariants_markdown(df) + "\n"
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
        logger.critical(f"出力 invariant の流れの表の作成に失敗しました: {e}", exc_info=True)
        sys.exit(1)
