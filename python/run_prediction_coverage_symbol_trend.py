"""
予想を出せなかった銘柄ごとの表を出すスクリプト（#2774。CLI ラッパー）

results/prediction_coverage の日ごとの JSON の stale・error・other の一覧を読み、節と銘柄ごとに
続いた日数と種類ごとの数を1行にした表を CSV か Markdown で出す。Markdown では、節と種類ごとの
一覧の鍵のあった日の数（#3485）と、読んだ記録の日の数を表の後ろに添える。読むだけで、DB にもファイルにも書かない（--output を渡したときだけそのファイルに書く）。
"""

import argparse
import os
import sys

from src.reporting.prediction_coverage_symbol_trend import (
    format_prediction_coverage_symbol_trend_csv,
    format_prediction_coverage_symbol_trend_markdown,
    format_recorded_days_lines,
    load_prediction_coverage_symbol_trend,
)
from src.utils.data_path_utils import get_results_dir
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="予想を出せなかった銘柄ごとの表を作る")
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="予想の回の記録の置き場（省略時は results/prediction_coverage）",
    )
    parser.add_argument("--format", choices=["csv", "markdown"], default="markdown")
    parser.add_argument("--output", type=str, default=None, help="書き出す先（省略時は標準出力）")
    return parser.parse_args()


def main():
    args = parse_args()
    record_dir = args.dir or os.path.join(get_results_dir(), "prediction_coverage")
    trend = load_prediction_coverage_symbol_trend(record_dir)

    if args.format == "csv":
        text = format_prediction_coverage_symbol_trend_csv(trend.table)
    else:
        footer = format_recorded_days_lines(trend.recorded_days)
        footer.append(f"記録のある日: {trend.n_record_days}")
        text = (
            format_prediction_coverage_symbol_trend_markdown(trend.table)
            + "\n\n"
            + "\n".join(footer)
            + "\n"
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
        logger.critical(f"予想を出せなかった銘柄ごとの表の作成に失敗しました: {e}", exc_info=True)
        sys.exit(1)
