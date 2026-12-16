"""
週次ルール評価の記録の飛ばした銘柄を銘柄ごとの表で出すスクリプト（#3463。CLI ラッパー）

results/rule_evaluation の回ごとの JSON を読み、有効ルールなしで消した銘柄と売りだけで残した
銘柄を、種類・市場・銘柄ごとに1行（載った回の数・最初の回・最後の回・直近から続けて載った回の数・
鍵があった回の数）の表にし、CSV か Markdown で出す。読むだけで、DB にもファイルにも書かない
（--output を渡したときだけそのファイルに書く）。本番のジョブには組み込まない。
"""

import argparse
import os
import sys

from src.reporting.rule_evaluation_symbol_runs import (
    format_symbol_runs_csv,
    format_symbol_runs_markdown,
    load_rule_evaluation_symbol_runs,
)
from src.utils.data_path_utils import get_results_dir
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="週次ルール評価の飛ばした銘柄を銘柄ごとの表にする")
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="記録の置き場（省略時は results/rule_evaluation）",
    )
    parser.add_argument("--tail", type=int, default=None, help="直近 N 回の記録だけ読む")
    parser.add_argument("--format", choices=["csv", "markdown"], default="markdown")
    parser.add_argument("--output", type=str, default=None, help="書き出す先（省略時は標準出力）")
    return parser.parse_args()


def main():
    args = parse_args()
    record_dir = args.dir or os.path.join(get_results_dir(), "rule_evaluation")
    df = load_rule_evaluation_symbol_runs(record_dir, tail=args.tail)

    text = (
        format_symbol_runs_csv(df)
        if args.format == "csv"
        else format_symbol_runs_markdown(df) + "\n"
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
        logger.critical(f"週次ルール評価の飛ばした銘柄の表の作成に失敗しました: {e}", exc_info=True)
        sys.exit(1)
