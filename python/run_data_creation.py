"""
株価データ取得・特徴量生成・保存スクリプト

単一銘柄: py run_data_creation.py --market us --symbol AAPL
バッチ:   py run_data_creation.py --batch
取得のみ: py run_data_creation.py --market us --symbol AAPL --fetch-only
"""

import argparse
import sys

import src.market_data.yf_client as yf_client
from src.market_data.pipeline import (
    fetch_stock_data_with_features,
    run_batch_pipeline,
    save_stock_data_with_features,
)
from src.utils.logger import get_logger
from src.watchlist.batch_runner import load_target_symbols

logger = get_logger(__name__)


def run_single(market: str, symbol: str, start_date=None, end_date=None, fetch_only=False) -> bool:
    """単一銘柄のデータを取得・保存する。例外で落ちたら False（取得できないスキップは True）"""
    try:
        if fetch_only:
            result = fetch_stock_data_with_features(
                market=market,
                symbol=symbol,
                start_date=start_date,
                end_date=end_date,
            )
            if result is None:
                logger.warning(f"[取得失敗] {market}/{symbol}")
                return True
            market, symbol, data, _, quality_result = result
            if data is None:
                issues = [] if quality_result is None else quality_result.issues
                detail = ", ".join(f"{i.check}({i.level}): {i.detail}" for i in issues)
                logger.warning(f"[特徴量なし] {market}/{symbol} - 品質: {detail or '結果なし'}")
                return True
            logger.info(f"[取得完了] {market}/{symbol} - {len(data)}行")
        else:
            save_stock_data_with_features(
                market=market,
                symbol=symbol,
                start_date=start_date,
                end_date=end_date,
            )
    except Exception as e:
        logger.error(f"エラーが発生しました: {e}", exc_info=True)
        return False
    return True


def batch_ignored_args_error(
    batch: bool,
    market: str | None,
    symbol: str | None,
    start_date: str | None,
    end_date: str | None,
) -> str | None:
    """--batch で使わない引数が来たら断る理由を返す。使わない引数が無ければ None（#3295）

    黙って捨てると、1銘柄・指定の期間のつもりの呼び出しが全銘柄の取得と DB の書き込みになる。
    """
    if not batch:
        return None
    extra = [
        name
        for name, value in (
            ("--market", market),
            ("--symbol", symbol),
            ("--start_date", start_date),
            ("--end_date", end_date),
        )
        if value is not None
    ]
    if not extra:
        return None
    return (
        f"--batch はウォッチリストの全銘柄を既定の期間で取得し {' と '.join(extra)} を使いません。"
        "1銘柄や期間を指定するなら --batch を外して --market と --symbol で呼んでください"
    )


def main():
    from src.orchestration.port_wiring import wire_ports

    wire_ports()
    parser = argparse.ArgumentParser(description="株価データ取得・特徴量生成・保存スクリプト")
    parser.add_argument("--batch", action="store_true", help="ウォッチリストの全銘柄を並列取得する")
    parser.add_argument("--market", type=str, help="市場名（例: us, jp）")
    parser.add_argument("--symbol", type=str, help="銘柄コード（例: AAPL, 7203）")
    parser.add_argument("--start_date", type=str, default=None, help="開始日（YYYY-MM-DD）")
    parser.add_argument("--end_date", type=str, default=None, help="終了日（YYYY-MM-DD）")
    parser.add_argument(
        "--fetch-only", action="store_true", help="データ取得と特徴量生成のみ（DB保存しない）"
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="キャッシュを無効化して強制再取得する"
    )
    args = parser.parse_args()
    error = batch_ignored_args_error(
        batch=args.batch,
        market=args.market,
        symbol=args.symbol,
        start_date=args.start_date,
        end_date=args.end_date,
    )
    if error is not None:
        parser.error(error)

    if args.no_cache:
        yf_client.set_no_cache(True)

    if args.batch:
        tasks = load_target_symbols()
        result = run_batch_pipeline(tasks, fetch_only=args.fetch_only)
        if result.failed:
            logger.error("データ作成で失敗した銘柄がある: %d件", len(result.failed))
            sys.exit(1)
    else:
        if not args.market or not args.symbol:
            parser.error("--market と --symbol は必須です（--batch 指定時を除く）")
        ok = run_single(
            args.market, args.symbol, args.start_date, args.end_date, fetch_only=args.fetch_only
        )
        if not ok:
            sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.critical(f"データ作成 異常終了: {e}", exc_info=True)
        sys.exit(1)
