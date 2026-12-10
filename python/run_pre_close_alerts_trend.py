"""
引け前の評価の記録の流れの表を出すスクリプト（#2963。CLI ラッパー）

results/pre_close_alerts の日ごとの JSON を読み、日付・予想の時刻・評価しなかった理由・保有の数・
型ごとの数・損切りと利確の推奨の銘柄を日ごとに1行の表にし、CSV か Markdown で出す。
読むだけで、DB にもファイルにも書かない（--output を渡したときだけそのファイルに書く）。
本番のジョブには組み込まない。
"""

import argparse
import os
import sys

from src.reporting.pre_close_alerts_trend import (
    format_pre_close_alerts_csv,
    format_pre_close_alerts_markdown,
    load_pre_close_alerts_trend,
    tail_days,
)
from src.utils.data_path_utils import get_results_dir
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="引け前の評価の記録の流れを表にする")
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="記録の置き場（省略時は results/pre_close_alerts）",
    )
    parser.add_argument("--tail", type=int, default=None, help="直近 N 日だけ出す")
    parser.add_argument("--format", choices=["csv", "markdown"], default="markdown")
    parser.add_argument("--output", type=str, default=None, help="書き出す先（省略時は標準出力）")
    return parser.parse_args()


def main():
    args = parse_args()
    record_dir = args.dir or os.path.join(get_results_dir(), "pre_close_alerts")
    df = load_pre_close_alerts_trend(record_dir)
    if args.tail is not None:
        df = tail_days(df, args.tail)

    if args.format == "csv":
        text = format_pre_close_alerts_csv(df)
    else:
        text = format_pre_close_alerts_markdown(df) + "\n"
    if args.output:
        with open(args.output, "w", encoding="utf-8", newline="") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.critical(f"引け前の評価の流れの表の作成に失敗しました: {e}", exc_info=True)
        sys.exit(1)
