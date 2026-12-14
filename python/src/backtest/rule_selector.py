"""
銘柄×ルール評価エンジン（週次ジョブ用）

全ウォッチリスト銘柄に対してルールをバックテストし、
判定基準を満たす「最優秀ルール」を DuckDB に保存する。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.backtest.rule_backtester import run_rule_backtest
from src.backtest.rules import ALL_RULES
from src.backtest.walk_forward_report import _FAILED_RESULT_LIMIT, _failed_symbol_lines
from src.utils.db.rule_results import (
    delete_rule_best,
    delete_rule_best_except,
    insert_rule_best_sell_only_if_missing,
    load_held_symbols,
    load_rule_best_all,
    mark_rule_best_sell_only,
    mark_rule_best_sell_only_except,
    upsert_rule_best,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

_WATCHLIST_PATH = Path(__file__).parent.parent.parent / "config" / "watchlist.json"

# 有効ルールの判定閾値
_MIN_WIN_RATE = 0.50
_MIN_NET_PROFIT = 0.0


def _load_symbols(market: str) -> list[str]:
    with open(_WATCHLIST_PATH, encoding="utf-8") as f:
        data = json.load(f)
    return data.get(market, [])


def _select_best_rule(results: list[dict[str, Any]]) -> dict[str, Any] | None:
    """
    勝率50%以上 AND 純利益プラス の条件を満たすルールを選ぶ。
    複数該当する場合は win_rate → net_profit の優先順で選択。
    """
    valid = [
        r for r in results if r["win_rate"] >= _MIN_WIN_RATE and r["net_profit"] > _MIN_NET_PROFIT
    ]
    if not valid:
        return None
    return max(valid, key=lambda r: (r["win_rate"], r["net_profit"]))


def _insert_sell_only_row(
    market: str,
    symbol: str,
    results: list[dict[str, Any]],
    backtest_start: str,
    backtest_end: str,
) -> None:
    """行が無ければ、その回の結果の先頭（win_rate の順）のルールで売りだけの行を足す（#1801）。

    値はその回の評価のまま書く。行があれば触らない（印は呼び元が立てる）。
    """
    top = max(results, key=lambda r: (r["win_rate"], r["net_profit"]))
    if insert_rule_best_sell_only_if_missing(
        market=market,
        symbol=symbol,
        best_rule=top["rule"],
        win_rate=top["win_rate"],
        net_profit=top["net_profit"],
        num_trades=top["num_trades"],
        profit_factor=top.get("profit_factor"),
        max_drawdown=top.get("max_drawdown", 0.0),
        backtest_start=backtest_start,
        backtest_end=backtest_end,
    ):
        logger.info(f"  [{symbol}] 保有中で行が無い → {top['rule']} で売りだけの行を作る")


def evaluate_all_symbols(
    market: str,
    backtest_start: str,
    backtest_end: str,
    initial_cash: float = 1_000_000,
    fee_rate: float = 0.001,
    slippage: float = 0.001,
    stop_loss_pct: float | None = 0.07,
    symbols: list[str] | None = None,
) -> dict[str, Any]:
    """
    ウォッチリスト全銘柄をバックテストし、最優秀ルールを DB に保存する。

    Args:
        market: マーケット識別子
        backtest_start: バックテスト開始日
        backtest_end: バックテスト終了日
        initial_cash: 初期資金
        fee_rate: 片道手数料率
        slippage: スリッページ率
        stop_loss_pct: ストップロス率
        symbols: 評価対象銘柄リスト（Noneでウォッチリスト全銘柄）

    Returns:
        {"evaluated": int, "effective": int, "skipped": int, "errors": int,
         "symbol_errors": int, "other_errors": int, "failed_symbols": list[str],
         "best_rule_counts": dict[str, int], "skipped_kept_sell_only": int,
         "skipped_deleted_symbols": list[str], "skipped_kept_sell_only_symbols": list[str]}
        symbol_errors は評価が例外で落ちた銘柄の数、other_errors は errors のうち銘柄でない失敗の数、
        failed_symbols は落ちた銘柄の `market/symbol: error`（先頭5件と「ほか N 件」、#2509）。
        skipped は有効ルールなしの銘柄の数、errors は値段の取得の失敗か終値の全欠けか、
        評価（ルール1つの例外と保存を含む）が例外で落ちた銘柄の数に、ウォッチリストから
        外れた銘柄の行の削除の失敗（1回）と保有の読み込みの失敗（1回）を足したもの。
        errors の銘柄の行は消さない。保有を読めない回は、どの銘柄の行も消さない。
        保有中（約定待ちの買いを含む）の銘柄の行は、有効ルールが無くても、ウォッチリストから
        外れていても消さない。消すとルールの SELL の判定から外れる（#1566）。
        そうして残した行（保有を読めない回の有効ルールなし・ウォッチリストの外の行を含む）には
        売りだけの印を立て、新規買いを出さない。有効ルールが選ばれた行は印を下ろす（#1797）。
        保有中で有効ルールが無く行も無い銘柄には、その回の結果の先頭のルールで売りだけの行を
        作り、ルールの SELL の判定に戻す（#1801）。結果が空か保有を読めない回は作らない。
    """
    target_symbols = symbols or _load_symbols(market)
    logger.info(f"ルール評価開始: {len(target_symbols)} 銘柄 ({market})")

    evaluated = 0
    effective = 0
    skipped = 0
    errors = 0
    failed_rows: list[dict[str, Any]] = []
    # 見える化だけの数（#2722）。選び方・書き込み・知らせには効かない
    skipped_kept_sell_only = 0
    best_rule_counts: dict[str, int] = {}
    # 有効ルールなしで行を消した銘柄と売りだけで残した銘柄の名前（#3253）。見える化だけ
    skipped_deleted_symbols: list[str] = []
    skipped_kept_sell_only_symbols: list[str] = []

    held_symbols: set[str] | None = None
    try:
        held_symbols = load_held_symbols()
    except Exception as exc:
        logger.error(f"保有の読み込みに失敗。この回は行を消さない: {exc}", exc_info=True)
        errors += 1

    for i, symbol in enumerate(target_symbols, 1):
        logger.info(f"[{i}/{len(target_symbols)}] {market}/{symbol} 評価中...")
        try:
            results = run_rule_backtest(
                market=market,
                symbol=symbol,
                rules=ALL_RULES,
                start=backtest_start,
                end=backtest_end,
                initial_cash=initial_cash,
                fee_rate=fee_rate,
                slippage=slippage,
                stop_loss_pct=stop_loss_pct,
                # 評価できない銘柄を有効ルールなしと混ぜず、
                # 下の except で errors に数えて前の行を残す（#1270・#1588）
                raise_on_fetch_failure=True,
            )
            evaluated += 1

            best = _select_best_rule(results)
            if best is None:
                if held_symbols is not None and symbol in held_symbols and results:
                    # 行が消えたまま保有中の銘柄は、ルールの SELL の判定に戻すため、
                    # その回の先頭のルールで売りだけの行を作る（#1801、3350 の形）
                    _insert_sell_only_row(market, symbol, results, backtest_start, backtest_end)
                if held_symbols is None or symbol in held_symbols:
                    # 保有中は SELL の判定に行が要る（#1566）。手放した後の週の残りに
                    # 基準を外れたルールで新規買いが出ないよう、売りだけの印を立てる（#1797）
                    mark_rule_best_sell_only(market=market, symbol=symbol)
                    skipped_kept_sell_only += 1
                    skipped_kept_sell_only_symbols.append(symbol)
                    logger.info(
                        f"  [{symbol}] 有効ルールなし → 保有中か不明なので行を売りだけで残す"
                    )
                else:
                    # 前の週の有効の行を残すと、基準を外れたルールで新規買いが出る（#1275）
                    delete_rule_best(market=market, symbol=symbol)
                    skipped_deleted_symbols.append(symbol)
                    logger.info(f"  [{symbol}] 有効ルールなし → 前の行を消してスキップ")
                skipped += 1
                continue

            upsert_rule_best(
                market=market,
                symbol=symbol,
                best_rule=best["rule"],
                win_rate=best["win_rate"],
                net_profit=best["net_profit"],
                num_trades=best["num_trades"],
                profit_factor=best.get("profit_factor"),
                max_drawdown=best.get("max_drawdown", 0.0),
                backtest_start=backtest_start,
                backtest_end=backtest_end,
            )
            effective += 1
            best_rule_counts[best["rule"]] = best_rule_counts.get(best["rule"], 0) + 1
            logger.info(
                f"  [{symbol}] 最優秀: {best['rule']}"
                f"  勝率={best['win_rate']:.1%}  純利益=JPY{best['net_profit']:+,.0f}"
            )

        except Exception as exc:
            # 失敗は有効ルールなしと分けて数え、呼び出し元がジョブを失敗にできるようにする（#1087）。
            # ほかの銘柄の評価は止めない。
            logger.error(f"  [{symbol}] 評価失敗: {exc}", exc_info=True)
            errors += 1
            failed_rows.append({"market": market, "symbol": symbol, "error": exc})

    if symbols is None and target_symbols:
        # 外れた銘柄の行を残すと、16:30 のルールの発注で新規買いが出続ける（#1294）
        # 保有中の銘柄は外れていても残し（#1566）、売りだけの印を立てる（#1797）。
        # 保有を読めない回は消さず、印だけ立てる
        try:
            if held_symbols is not None:
                delete_rule_best_except(
                    market=market, keep_symbols=[*target_symbols, *sorted(held_symbols)]
                )
            mark_rule_best_sell_only_except(market=market, keep_symbols=target_symbols)
        except Exception as exc:
            logger.error(f"ウォッチリスト外の行の削除に失敗: {exc}", exc_info=True)
            errors += 1

    summary = {
        "evaluated": evaluated,
        "effective": effective,
        "skipped": skipped,
        "errors": errors,
        # どの銘柄の行が前の週のまま残るかを知らせに出す。errors から銘柄の分を除いた残りが
        # 保有の読み込みと外の行の削除の失敗（#2509、#2495 と同じ形）
        "symbol_errors": len(failed_rows),
        "other_errors": errors - len(failed_rows),
        "failed_symbols": _failed_symbol_lines(failed_rows, _FAILED_RESULT_LIMIT),
        # 有効の銘柄を選ばれたルールごとに数えた数と、飛ばしのうち売りだけの印で残した数。
        # 行を消した数は skipped - skipped_kept_sell_only（#2722）
        "best_rule_counts": best_rule_counts,
        "skipped_kept_sell_only": skipped_kept_sell_only,
        # 飛ばした銘柄の名前を全部、評価した順に（#3253）。件数で切らない
        "skipped_deleted_symbols": skipped_deleted_symbols,
        "skipped_kept_sell_only_symbols": skipped_kept_sell_only_symbols,
    }
    logger.info(
        f"ルール評価完了: 評価={evaluated}  有効={effective}  スキップ={skipped}  失敗={errors}"
    )
    return summary


def print_rule_summary(market: str) -> None:
    """DB に保存された最優秀ルール一覧を表示する。"""
    df = load_rule_best_all(market)
    if df.empty:
        print("データなし（まだ評価が実行されていません）")
        return

    print(f"\n{'=' * 70}")
    print(f"  最優秀ルール一覧: {market}  ({len(df)} 銘柄)")
    print(f"{'=' * 70}")
    print(f"{'銘柄':>6}  {'ルール':<22}  {'勝率':>6}  {'純利益(円)':>12}  {'取引数':>6}")
    print("-" * 60)
    for _, row in df.iterrows():
        profit_str = f"JPY{row['net_profit']:>+,.0f}"
        print(
            f"{row['symbol']:>6}  {row['best_rule']:<22}  {row['win_rate']:>5.1%}"
            f"  {profit_str:>12}  {row['num_trades']:>6}"
        )
    print(f"{'=' * 70}")
