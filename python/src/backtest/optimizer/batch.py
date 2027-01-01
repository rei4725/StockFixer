"""ウォッチリスト全銘柄へのバッチ最適化（グリッド / Optuna）。

最適化計算は並列（DuckDB 読み込みのみ）、結果保存は呼び出し側のスレッドで逐次
（optimal_params.json の同時書き込み破損を防止）。どちらも終わった銘柄から保存する。
"""

from datetime import date, datetime, timedelta
from typing import Any, Optional

from src.backtest.optimizer.code_version import (
    is_other_version,
    optimize_code_version,
    row_version,
    version_counts,
)
from src.backtest.optimizer.grid import run_optimization
from src.backtest.optimizer.optuna_search import run_optuna_optimization
from src.backtest.optimizer.persistence import (
    OptimalParamsCorruptedError,
    get_optimal_params,
    save_optimal_params_json,
    save_optimization_results,
)
from src.utils.db import load_stock_features
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _task_market_symbol(task: Any) -> tuple[str, str]:
    """task（SymbolTask または dict）から (market, symbol) を読む。market を先に読む。

    Raises:
        KeyError: dict に market か symbol の鍵が無いとき
    """
    market = getattr(task, "market", None) or task["market"]
    symbol = getattr(task, "symbol", None) or task["symbol"]
    return market, symbol


def _optimized_at(existing: Optional[dict[str, Any]]) -> datetime:
    """行の最適化の日時を返す。行が無い・日時が読めない銘柄は最も古い日時とする。"""
    if not existing or not existing.get("timestamp"):
        return datetime.min
    try:
        return datetime.fromisoformat(existing["timestamp"]).replace(tzinfo=None)
    except (TypeError, ValueError):
        return datetime.min


def count_code_versions(tasks: list) -> dict[str, int]:
    """対象の銘柄の行の版ごとの数（版の無い行は unrecorded、行の無い銘柄は missing）。

    market か symbol を読めない銘柄は行を引けないので missing に数える。

    Raises:
        OptimalParamsCorruptedError: 既存の結果が読めないとき
    """
    versions = []
    for task in tasks:
        try:
            market, symbol = _task_market_symbol(task)
        except (KeyError, TypeError):
            versions.append(row_version(None))
            continue
        versions.append(row_version(get_optimal_params(market, symbol)))
    return version_counts(versions)


def count_optimization_backlog(tasks: list, skip_days: int) -> tuple[int, Optional[date]]:
    """run_optimize_batch の skip_days で飛ばされない銘柄の数と、その中の最も古い最適化の日を返す。

    記録の無い銘柄は数に入れ、最も古い日の比べには入れない（記録が1つも無ければ None）。
    版が今と違う銘柄は skip_days の内でも数に入れる（#3941）。
    特徴量の無い銘柄（バッチは skipped で返す）も区別せず数えるので、数は上からの見込みである。

    Raises:
        OptimalParamsCorruptedError: 既存の結果が読めないとき
    """
    cutoff = datetime.now() - timedelta(days=skip_days)
    current_version = optimize_code_version()
    remaining = 0
    oldest: Optional[datetime] = None
    for task in tasks:
        market, symbol = _task_market_symbol(task)
        existing = get_optimal_params(market, symbol)
        last_optimized = _optimized_at(existing)
        if last_optimized > cutoff and not is_other_version(existing, current_version):
            continue
        remaining += 1
        if last_optimized != datetime.min and (oldest is None or last_optimized < oldest):
            oldest = last_optimized
    return remaining, oldest.date() if oldest else None


def _oldest_optimized_first(tasks: list, current_version: str) -> list:
    """版が今と違う銘柄を先に、その内で最後に最適化した日が古い銘柄から並べる。
    同じ日なら発注に使う jp を先にする（#1522・#3941）。

    全銘柄に丸1日以上かかるため、毎週同じ先頭の銘柄から計算すると後ろの銘柄に届かない。
    同じ日で同じ市場の銘柄は渡された順のまま。既存の結果が読めないときは順を変えない
    （銘柄ごとの扱いは run_optimize_batch の中の読み出しと保存に任せる）。
    """
    keyed = []
    for task in tasks:
        market, symbol = _task_market_symbol(task)
        try:
            existing = get_optimal_params(market, symbol)
        except OptimalParamsCorruptedError as e:
            logger.error(f"既存の最適パラメータが読めないため計算の順を変えません: {e}")
            return tasks
        same_version = not is_other_version(existing, current_version)
        keyed.append(((same_version, _optimized_at(existing).date(), market != "jp"), task))
    keyed.sort(key=lambda item: item[0])
    return [task for _, task in keyed]


def run_optimize_batch(
    tasks: list,
    model_type: str = "XGBoostModel",
    ensemble: bool = False,
    source: str = "file",
    n_splits: int = 5,
    initial_cash: float = 1_000_000,
    fee_rate: float = 0.001,
    slippage: Optional[float] = None,
    dynamic_slippage: bool = True,
    position_sizing: str = "full",
    position_fraction: float = 0.5,
    atr_risk_pcts: Optional[list[float]] = None,
    atr_multipliers: Optional[list[float]] = None,
    atr_min_fraction: float = 0.1,
    atr_max_fraction: float = 1.0,
    threshold_min: float = 0.0,
    threshold_max: float = 0.015,
    threshold_step: float = 0.001,
    optimize_risk: bool = False,
    max_workers: int = 3,
    sort_by: str = "sharpe_ratio",
    skip_days: Optional[int] = None,
) -> list[dict[str, Any]]:
    """
    ウォッチリストの全銘柄に対してバックテスト最適化をバッチ実行する。

    tasks は呼び出し元（orchestration 等）で load_target_symbols() して渡す。

    最適化計算（並列） — DuckDB読み込みのみ・書き込みなし
    結果保存（逐次） — 計算が終わった銘柄から呼び出し側のスレッドで1件ずつ保存し、
    optimal_params.json の同時書き込み破損を防ぎつつ、中断時もそれまでの結果を残す

    計算の順は、版が今と違う銘柄を先に、その内で最後に最適化した日が古い銘柄から
    （同じ日なら jp を先に）とする（#1522・#3941）。skip_days の内でも版の違う銘柄は飛ばさない

    source が file のとき、stock_features に行が無い銘柄は計算せず skipped で返す（#1579）

    Args:
        tasks: 対象銘柄タスクリスト（SymbolTask または dict）
        model_type: モデルタイプ
        ensemble: XGBoost+LightGBMアンサンブル予測を使用するか
        source: データソース
        n_splits: Walk-Forward分割数
        initial_cash: 初期資金
        fee_rate: 取引手数料率
        slippage: スリッページ
        position_sizing: ポジションサイジング種別
        position_fraction: fixed モード用比率
        atr_risk_pcts: ATR リスク割合の候補一覧
        atr_multipliers: ATR 倍率の候補一覧
        atr_min_fraction: ATR 建玉下限比率
        atr_max_fraction: ATR 建玉上限比率
        threshold_min: 閾値の最小値
        threshold_max: 閾値の最大値
        threshold_step: 閾値のステップ
        optimize_risk: ストップロス・テイクプロフィットもグリッドサーチするか
        max_workers: 並列数
        sort_by: 最適パラメータ選定基準
        skip_days: 最終最適化からこの日数以内ならスキップ（None=常に実行）

    Returns:
        各銘柄の結果サマリー list[dict]
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    current_version = optimize_code_version()
    symbols = _oldest_optimized_first(tasks, current_version)
    if not symbols:
        logger.warning("対象銘柄がありません。")
        return []

    logger.info(f"全銘柄最適化バッチ開始: {len(symbols)}銘柄 / 並列数={max_workers}")

    def _optimize_task(task: Any) -> dict[str, Any]:
        market, symbol = _task_market_symbol(task)

        # スキップ判定: 直近 skip_days 日以内に今と同じ版のコードで最適化済みならスキップ。
        # 版の違う（版の無い）行は前のコードの値なので、日数の内でも計算し直す（#3941）
        if skip_days is not None:
            try:
                existing = get_optimal_params(market, symbol)
            except OptimalParamsCorruptedError as e:
                # 既存の結果が無いとみなして最適化・上書きすると、良い結果を消すため止める
                logger.error(f"[{market}/{symbol}] 既存の最適パラメータが読めないため中止: {e}")
                return {"market": market, "symbol": symbol, "status": "error", "error": str(e)}
            if is_other_version(existing, current_version):
                if existing:
                    logger.info(
                        f"[{market}/{symbol}] 版が今と違うため計算し直す"
                        f"（{row_version(existing)} → {current_version}）"
                    )
            elif existing and existing.get("timestamp"):
                try:
                    last_optimized = datetime.fromisoformat(existing["timestamp"])
                    if datetime.now() - last_optimized < timedelta(days=skip_days):
                        logger.info(
                            f"[{market}/{symbol}] スキップ"
                            f"（最終最適化: {last_optimized.strftime('%Y-%m-%d %H:%M')}"
                            f", {skip_days}日以内）"
                        )
                        return {
                            "market": market,
                            "symbol": symbol,
                            "status": "skipped",
                            "reason": "recent",
                        }
                except ValueError:
                    pass  # timestamp パース失敗時は通常実行

        try:
            # 特徴量の無い銘柄はグリッドの組ごとに同じ ERROR を出すので、1回だけ確かめて飛ばす。
            # 読めなかった日は無いと取り違えず、下の except で error に数える（#1579）
            if source == "file":
                features = load_stock_features(market, symbol, raise_on_error=True)
                if features is None or features.empty:
                    logger.warning(f"[{market}/{symbol}] スキップ（stock_features にデータなし）")
                    return {
                        "market": market,
                        "symbol": symbol,
                        "status": "skipped",
                        "reason": "no_features",
                    }

            result_df = run_optimization(
                market=market,
                symbol=symbol,
                model_type=model_type,
                ensemble=ensemble,
                source=source,
                n_splits=n_splits,
                initial_cash=initial_cash,
                fee_rate=fee_rate,
                slippage=slippage,
                dynamic_slippage=dynamic_slippage,
                position_sizing=position_sizing,
                position_fraction=position_fraction,
                atr_risk_pcts=atr_risk_pcts,
                atr_multipliers=atr_multipliers,
                atr_min_fraction=atr_min_fraction,
                atr_max_fraction=atr_max_fraction,
                threshold_min=threshold_min,
                threshold_max=threshold_max,
                threshold_step=threshold_step,
                optimize_risk=optimize_risk,
            )
            return {"market": market, "symbol": symbol, "status": "success", "result_df": result_df}
        except Exception as e:
            logger.error(f"[{market}/{symbol}] 最適化エラー: {e}", exc_info=True)
            return {"market": market, "symbol": symbol, "status": "error", "error": str(e)}

    summary = []
    success_count = 0
    error_count = 0
    skip_count = 0
    # スキップの内訳（#1980）。数え方は変えず、完了の行の末尾に書き足すだけ
    recent_count = 0
    no_feature_symbols: list[str] = []

    def _save_result(res: dict[str, Any]) -> None:
        nonlocal success_count, error_count, skip_count, recent_count
        market = res["market"]
        symbol = res["symbol"]
        if res["status"] == "skipped":
            reason = res.get("reason")
            summary.append(
                {"market": market, "symbol": symbol, "status": "skipped", "reason": reason}
            )
            skip_count += 1
            if reason == "no_features":
                no_feature_symbols.append(f"{market}/{symbol}")
            else:
                recent_count += 1
            return
        if res["status"] != "success":
            logger.error(f"[{market}/{symbol}] スキップ（最適化失敗）: {res.get('error')}")
            summary.append(
                {"market": market, "symbol": symbol, "status": "error", "error": res.get("error")}
            )
            error_count += 1
            return

        result_df = res["result_df"]
        try:
            csv_path = save_optimization_results(result_df, market, symbol)
            json_path = save_optimal_params_json(result_df, market, symbol, sort_by=sort_by)
            if not json_path:
                # 全候補が error の行だけで保存されなかった銘柄を成功に数えない（#1285）
                logger.error(f"[{market}/{symbol}] 有効な最適化結果なし（最適パラメータ未保存）")
                summary.append(
                    {
                        "market": market,
                        "symbol": symbol,
                        "status": "error",
                        "error": "有効な最適化結果なし",
                    }
                )
                error_count += 1
                return
            logger.info(f"[{market}/{symbol}] 保存完了 CSV={csv_path} JSON={json_path}")
            summary.append({"market": market, "symbol": symbol, "status": "success"})
            success_count += 1
        except Exception as e:
            logger.error(f"[{market}/{symbol}] 保存エラー: {e}", exc_info=True)
            summary.append({"market": market, "symbol": symbol, "status": "error", "error": str(e)})
            error_count += 1

    # 計算は並列、保存は呼び出し側のスレッドで終わった順に逐次（JSON書き込みの競合を防止）。
    # 全銘柄を待たずに保存し、途中で中断されてもそれまでの結果を残す（#1094）
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_optimize_task, task): task for task in symbols}
        for future in as_completed(futures):
            _save_result(future.result())

    logger.info(
        f"全銘柄最適化バッチ完了: 成功={success_count} / スキップ={skip_count} / エラー={error_count}"
        f"（うち最適化済み={recent_count}・特徴量なし={len(no_feature_symbols)}）"
    )
    if no_feature_symbols:
        # 銘柄ごとの WARNING は上で出しているので、まとめの行は完了の行と同じ INFO にする
        logger.info(f"全銘柄最適化バッチの特徴量なしの銘柄: {', '.join(no_feature_symbols)}")
    return summary


def run_optuna_batch(
    tasks: list,
    model_type: str = "XGBoostModel",
    ensemble: bool = False,
    source: str = "file",
    n_splits: int = 5,
    n_trials: int = 50,
    max_workers: int = 3,
    sort_by: str = "sharpe_ratio",
) -> list[dict[str, Any]]:
    """
    ウォッチリスト全銘柄に Optuna 最適化をバッチ実行し、
    optimal_params.json を更新する（週次スケジューラから呼び出す）。

    tasks は呼び出し元（orchestration 等）で load_target_symbols() して渡す。

    Args:
        tasks: 対象銘柄タスクリスト（SymbolTask または dict）
        n_trials: 銘柄ごとの Optuna 試行回数
        max_workers: 並列数
        その他: ``run_optuna_optimization`` と同様

    Returns:
        各銘柄の結果サマリー list[dict[str, Any]]
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    symbols = tasks
    if not symbols:
        logger.warning("対象銘柄がありません。")
        return []

    logger.info(
        f"Optunaバッチ最適化開始: {len(symbols)}銘柄 / n_trials={n_trials} / 並列={max_workers}"
    )

    def _task(task: Any) -> dict[str, Any]:
        m, s = _task_market_symbol(task)
        try:
            result_df = run_optuna_optimization(
                market=m,
                symbol=s,
                model_type=model_type,
                ensemble=ensemble,
                source=source,
                n_splits=n_splits,
                n_trials=n_trials,
                sort_by=sort_by,
            )
            return {"market": m, "symbol": s, "status": "success", "result_df": result_df}
        except Exception as e:
            logger.error(f"[{m}/{s}] Optuna最適化エラー: {e}", exc_info=True)
            return {"market": m, "symbol": s, "status": "error", "error": str(e)}

    summary: list[dict[str, Any]] = []
    success = 0
    error = 0

    def _save_result(res: dict[str, Any]) -> None:
        nonlocal success, error
        m, s = res["market"], res["symbol"]
        if res["status"] != "success":
            summary.append({"market": m, "symbol": s, "status": "error", "error": res.get("error")})
            error += 1
            return
        try:
            json_path = save_optimal_params_json(res["result_df"], m, s, sort_by=sort_by)
            if not json_path:
                # 有効な行が無く保存されなかった銘柄を成功に数えない（#1293）
                logger.error(f"[{m}/{s}] 有効な最適化結果なし（最適パラメータ未保存）")
                summary.append(
                    {"market": m, "symbol": s, "status": "error", "error": "有効な最適化結果なし"}
                )
                error += 1
                return
            summary.append({"market": m, "symbol": s, "status": "success"})
            success += 1
        except Exception as e:
            logger.error(f"[{m}/{s}] 保存エラー: {e}", exc_info=True)
            summary.append({"market": m, "symbol": s, "status": "error", "error": str(e)})
            error += 1

    # 計算は並列、保存は呼び出し側のスレッドで終わった順に逐次（JSON書き込みの競合を防止）。
    # 全銘柄を待たずに保存し、途中で中断されてもそれまでの結果を残す（#1107）
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_task, t): t for t in symbols}
        for future in as_completed(futures):
            _save_result(future.result())

    logger.info(f"Optunaバッチ最適化完了: 成功={success} / エラー={error}")
    return summary
