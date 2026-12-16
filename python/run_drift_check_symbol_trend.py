"""
日次ドリフトチェックで超えた銘柄ごとの表を出すスクリプト（#2352。CLI ラッパー）

results/drift_check の日ごとの JSON の超えた銘柄の一覧を読み、銘柄ごとに超えた日の数・扱いの内訳を
1行にした表を CSV か Markdown で出す。Markdown では、判定していない日（判定した銘柄が0の日、#3435）の
数と、一覧のある日・無い日の数を表の後ろに添える。
読むだけで、DB にもファイルにも書かない（--output を渡したときだけそのファイルに書く）。
"""

import argparse
import os
import sys

from src.reporting.drift_check_symbol_trend import (
    format_drift_symbol_trend_csv,
    format_drift_symbol_trend_markdown,
    load_drift_symbol_trend,
)
from src.utils.data_path_utils import get_results_dir
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="日次ドリフトチェックで超えた銘柄ごとの表を作る")
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="ドリフトチェックの記録の置き場（省略時は results/drift_check）",
    )
    parser.add_argument("--format", choices=["csv", "markdown"], default="markdown")
    parser.add_argument("--output", type=str, default=None, help="書き出す先（省略時は標準出力）")
    return parser.parse_args()


def main():
    args = parse_args()
    record_dir = args.dir or os.path.join(get_results_dir(), "drift_check")
    trend = load_drift_symbol_trend(record_dir)

    if args.format == "csv":
        text = format_drift_symbol_trend_csv(trend.table)
    else:
        text = (
            format_drift_symbol_trend_markdown(trend.table)
            + "\n\n"
            + f"判定していない日（判定した銘柄が0）: {trend.n_days_not_evaluated}\n"
            + f"一覧のある日: {trend.n_days_with_list}、"
            + f"一覧の無い日: {trend.n_days_without_list}\n"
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
        logger.critical(f"ドリフトチェックの銘柄ごとの表の作成に失敗しました: {e}", exc_info=True)
        sys.exit(1)
