"""週次のバックテスト最適化のジョブ（weekly.py から移した。#2584）。"""

from src.orchestration.jobs.unavailable_gates import raise_if_optimization_mostly_failed
from src.orchestration.scheduler_cap_notice import OPTIMIZATION_SKIP_DAYS
from src.utils.logger import get_logger

logger = get_logger(__name__)


def run_weekly_optimization():
    """
    週次実行: 全銘柄バックテスト最適化バッチ

    週次モデル学習（土曜03:00）完了後に実行し、最適パラメータを更新する。

    流れ:
        1. ウォッチリスト全銘柄のグリッドサーチ（並列数3）
        2. 最適パラメータを config/optimal_params.json に保存
        3. 完了の知らせの後、結果が空か、全体か jp の失敗が線を超えた回はジョブの失敗にする
           （#1581・#1680）
    """
    import os

    logger.info("=== 週次バックテスト最適化開始 ===")

    use_optuna = os.getenv("USE_OPTUNA", "").strip().lower() in ("1", "true", "yes")
    n_trials = int(os.getenv("OPTUNA_N_TRIALS", "50"))

    try:
        from src.watchlist.batch_runner import load_target_symbols

        tasks = load_target_symbols()
        if use_optuna:
            from src.backtest.optimizer import run_optuna_batch

            logger.info("最適化エンジン: Optuna (n_trials=%d)", n_trials)
            results = run_optuna_batch(
                tasks,
                model_type="XGBoostModel",
                ensemble=False,
                source="file",
                n_splits=5,
                n_trials=n_trials,
                max_workers=3,
                sort_by="sharpe_ratio",
            )
        else:
            from src.backtest.optimizer import run_optimize_batch
            from src.orchestration.jobs.optimize_run_record import (
                finish_optimize_run_record,
                start_optimize_run_record,
            )

            logger.info("最適化エンジン: グリッドサーチ")
            # 回ごとの始まりと残りの数を残す。消えた回は終わりの欄が空のまま残る（#2479）
            run_record = start_optimize_run_record(tasks, OPTIMIZATION_SKIP_DAYS)
            # 走る間のメモリを測り、最大と時刻を記録に残す。消える原因が OOM かを確かめる（#2893）
            from src.orchestration.jobs.optimize_memory_trace import OptimizeMemoryTracer

            memory_tracer = OptimizeMemoryTracer(run_record)
            memory_tracer.start()
            try:
                # 全銘柄で丸1日以上かかり、デプロイの起き直しで消えた回は補完で始め直す。
                # その週に済んだ銘柄を飛ばし、続きから進める（#1081）
                results = run_optimize_batch(
                    tasks,
                    model_type="XGBoostModel",
                    ensemble=False,
                    source="file",
                    n_splits=5,
                    max_workers=3,
                    sort_by="sharpe_ratio",
                    skip_days=OPTIMIZATION_SKIP_DAYS,
                )
            finally:
                memory_tracer.stop()
            finish_optimize_run_record(run_record, results, tasks=tasks)
    except Exception as e:
        # 全体が落ちた回は失敗と知らせたうえで投げ直し、run_job に error と記録させる（#973）
        logger.error("週次バックテスト最適化失敗: %s", e, exc_info=True)
        try:
            from src.reporting.discord.discord_utils import send_optimization_failure

            send_optimization_failure(str(e))
        except Exception as notify_error:
            logger.error("週次最適化失敗通知失敗: %s", notify_error, exc_info=True)
        raise

    # skipped は成功に数えず、別に数える（#973）
    success = sum(1 for r in results if r.get("status") == "success")
    skipped = sum(1 for r in results if r.get("status") == "skipped")
    failed = len(results) - success - skipped
    logger.info(
        "=== 週次バックテスト最適化完了: 成功=%s, 失敗=%s, スキップ=%s ===",
        success,
        failed,
        skipped,
    )

    # Discord 完了通知
    try:
        from src.reporting.discord.discord_utils import send_optimization_completion

        send_optimization_completion(success=success, failed=failed, skipped=skipped)
    except Exception as e:
        logger.error("週次最適化完了通知失敗: %s", e, exc_info=True)

    raise_if_optimization_mostly_failed(results)
