"""
発注の記録の銘柄の一覧を銘柄ごとにまとめた表を出すスクリプト（#2994。CLI ラッパー）

results/orders（8:50）と results/orders/rule（16:30）の日ごとの JSON を読み、飛ばした保有・
止めた新規・断られた注文などの銘柄を、道・種類・銘柄ごとに載った日数・最初と最後の日の表にして
CSV か Markdown で出す。読むだけで、DB にもファイルにも書かない（--output を渡したときだけ書く）。
"""

import argparse
import os
import sys

from src.reporting.order_symbol_days import (
    format_order_symbol_days_csv,
    format_order_symbol_days_markdown,
    load_order_symbol_days,
)
from src.utils.data_path_utils import get_results_dir
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="発注の記録の銘柄の一覧を銘柄ごとに表にする")
    parser.add_argument(
        "--orders-dir",
        type=str,
        default=None,
        help="発注の記録の置き場（省略時は results/orders。16:30 の記録はその下の rule）",
    )
    parser.add_argument("--tail", type=int, default=None, help="道ごとの直近 N 日の記録だけ読む")
    parser.add_argument("--format", choices=["csv", "markdown"], default="markdown")
    parser.add_argument("--output", type=str, default=None, help="書き出す先（省略時は標準出力）")
    return parser.parse_args()


def main():
    args = parse_args()
    orders_dir = args.orders_dir or os.path.join(get_results_dir(), "orders")
    df = load_order_symbol_days(orders_dir, tail=args.tail)

    text = (
        format_order_symbol_days_csv(df)
        if args.format == "csv"
        else format_order_symbol_days_markdown(df) + "\n"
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
        logger.critical(f"発注の記録の銘柄ごとの表の作成に失敗しました: {e}", exc_info=True)
        sys.exit(1)
