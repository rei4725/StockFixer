"""日次ドリフト監視ジョブ。

daily.py からの責務分離（ファイル行数ガード対策）。run_daily_pipeline() の
step4、および手動実行（run_scheduler.py --run-now drift）の両方から呼ばれる。
"""

from datetime import datetime, timedelta, timezone

import pandas as pd

from src.orchestration.jobs.alert_streaks import record_drift_warn_streak
from src.orchestration.jobs.common import _drift_check_lock, skip_if_running
from src.orchestration.jobs.drift_record import (
    NO_CURRENT_SYMBOLS,
    NO_ROWS,
    NO_ROWS_AFTER_BOUNDARY,
    DriftCheckRecord,
    build_not_evaluated,
    build_skipped_day_record,
    build_triggered_symbols,
    elapsed_seconds,
    read_timer,
    write_drift_check_record,
)
from src.reporting.drift_thresholds import (
    DriftThresholds,
    hit_rate_lines,
    load_drift_thresholds,
    select_drifted_symbols,
)
from src.reporting.kpi import drop_stale_symbols
from src.utils.logger import get_logger

logger = get_logger(__name__)

# 銘柄別のモデルをこの日数以内に学び直した銘柄は、ドリフトの再学習から外す（#1331）
_RECENT_RETRAIN_DAYS = 7
_SYMBOL_MODEL_NAMES = ("StockXGBoostModel", "StockLightGBMModel")
# 最後の予想がこの日数より古い銘柄は、もう予想していない銘柄として判定から外す（#1359）。
# 予想は毎営業日なので、月次（#1335）の30日では外れた銘柄が1か月近く枠を取り続ける。
# 年末年始・大型連休の休場（暦で最長6日ほど）と採点の1日の遅れで今の銘柄を外さず、
# 外れた銘柄は2週ほどで外れる長さとして10日にする
_STALE_DAYS = 10


def _is_recently_retrained(market: str, symbol: str) -> bool:
    """銘柄別のモデルのファイルがすべて直近 _RECENT_RETRAIN_DAYS 日以内に更新されていれば True。"""
    import os

    from src.utils.data_path_utils import get_models_dir

    cutoff = datetime.now(timezone.utc) - timedelta(days=_RECENT_RETRAIN_DAYS)
    subdir = os.path.join(get_models_dir(), f"{market}_{symbol}")
    for name in _SYMBOL_MODEL_NAMES:
        path = os.path.join(subdir, f"{name}.joblib")
        if not os.path.exists(path):
            return False
        mtime = datetime.fromtimestamp(os.path.getmtime(path), tz=timezone.utc)
        if mtime < cutoff:
            return False
    return True


def _record_skipped_day(
    reason: str, changed_at: datetime | None, thresholds: DriftThresholds
) -> None:
    """判定に入る前に銘柄が残らなかった日に、連続回数を据え置き、日の記録を残す（#2796・#2882）。"""
    record_drift_warn_streak(False, not_evaluated=True)
    write_drift_check_record(
        build_skipped_day_record(
            reason,
            changed_at,
            thresholds.min_samples,
            thresholds.warn_share,
            thresholds.mae_threshold,
            thresholds.hit_rate_threshold,
        )
    )


def _symbol_hit_rate_lines(
    triggered: pd.DataFrame, thresholds: DriftThresholds, base_line: float
) -> dict[tuple[str, str], float] | None:
    """超えた銘柄ごとの、判定と同じ Hit Rate の線（#3538）。組めなければ None（記録だけに使う）。"""
    try:
        lines = hit_rate_lines(triggered, thresholds, base_line)
        keys = zip(triggered["market"], triggered["symbol"])
        return {(str(m), str(s)): float(line) for (m, s), line in zip(keys, lines)}
    except Exception as e:
        logger.error("ドリフトチェックの銘柄ごとの Hit Rate の線を組めず: %s", e, exc_info=True)
        return None


@skip_if_running(_drift_check_lock, "日次ドリフトチェック")
def run_daily_drift_check():
    """
    日次ドリフト監視: 直近 20 営業日の MAE / Hit Rate を監視し、閾値超過銘柄を自動再学習する。

    環境変数:
        DRIFT_MAE_THRESHOLD:       MAE 閾値の下限（デフォルト 0.02 = 2%）
        DRIFT_MAE_RELATIVE_RATIO:  全銘柄の MAE の中央値に掛ける倍率（デフォルト 1.5）。
                                   実効の線は下限と「中央値×倍率」の大きい方。
        DRIFT_HIT_RATE_THRESHOLD:  Hit Rate 閾値の上限（デフォルト 0.45 = 45%）
        DRIFT_HIT_RATE_RELATIVE_MARGIN: 全銘柄の Hit Rate の中央値から引く幅（デフォルト 0.20）。
                                   実効の線は上限と「中央値-幅」の小さい方。
        DRIFT_MIN_SAMPLES:         判定に必要な最小サンプル数（デフォルト 10）。
                                   これ未満の銘柄はサンプル不足のノイズとみなし対象外にする。
        DRIFT_MAX_RETRAIN_PER_RUN: 1回の実行で再学習する最大銘柄数（デフォルト 50）。
                                   超過分は MAE が悪い順に足切りし、翌営業日以降の判定に委ねる。
        DRIFT_WARN_SHARE:          判定した銘柄のうち閾値超えの割合がこれ以上の日を NF-303-3 の
                                   Warn と数える（デフォルト 0.15）。再学習には効かない。

    完了条件:
        - 閾値超過銘柄が存在する場合に銘柄別モデルを再学習
        - 再学習トリガーを Discord に通知
    """
    import os

    from src.prediction import challenger_window
    from src.prediction.db import load_drift_summary
    from src.utils.db.system_config import get_config_value

    thresholds = load_drift_thresholds()
    _max_retrain_default = os.environ.get("DRIFT_MAX_RETRAIN_PER_RUN", "50")
    max_retrain_per_run = int(get_config_value("drift.max_retrain_per_run", _max_retrain_default))

    logger.info(
        f"=== 日次ドリフトチェック開始 (MAE閾値={thresholds.mae_threshold:.2%}, "
        f"HitRate閾値={thresholds.hit_rate_threshold:.0%}, "
        f"最小サンプル数={thresholds.min_samples}, 再学習上限={max_retrain_per_run}) ==="
    )

    # 採点の行は版にかかわらず model_name="production" なので、production が最後に変わった
    # 時刻より後の予想だけで数え、入れ替え前のモデルの採点を窓に混ぜない（#2536）。
    # 境が分からなければ絞らない
    changed_at = challenger_window.current_production_changed_at()
    load_kwargs: dict[str, datetime] = {} if changed_at is None else {"since": changed_at}
    logger.info("ドリフトチェック: production の版の境=%s", changed_at)
    # 読み込みの失敗は投げて [4/6] の NON_CRITICAL の扱いに乗せる。行が無いだけの日はスキップ（#1271）
    summary = load_drift_summary(
        horizon=1, recent_n=20, model_name="production", raise_on_error=True, **load_kwargs
    )
    if summary is None or summary.empty:
        logger.info("ドリフトチェック: 精度データなし（スキップ）")
        reason = NO_ROWS if changed_at is None else NO_ROWS_AFTER_BOUNDARY
        _record_skipped_day(reason, changed_at, thresholds)
        return

    # ウォッチリストから外れて予想が止まった銘柄の凍った採点を、線の中央値・連続回数・
    # 知らせ・再学習の候補から外す。物差しは週次・月次と共通（#1335・#1350・#1359）
    before = len(summary)
    cutoff = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=_STALE_DAYS)
    summary = drop_stale_symbols(summary, cutoff)
    logger.info(
        "ドリフトチェック: 最後の予想が%s日より古い %s 銘柄を対象から除外",
        _STALE_DAYS,
        before - len(summary),
    )
    if summary.empty:
        logger.info("ドリフトチェック: 今の銘柄の精度データなし（スキップ）")
        _record_skipped_day(NO_CURRENT_SYMBOLS, changed_at, thresholds)
        return

    # 線を全銘柄の中央値に合わせる判定は月次レポートと共通（#1020・#1045・#1089）
    selection = select_drifted_symbols(summary, thresholds)
    mae_threshold = selection.mae_threshold
    hit_rate_threshold = selection.hit_rate_threshold
    logger.info(
        "ドリフトチェック: 実効MAE閾値=%.2f%% (中央値×%s と下限の大きい方)",
        mae_threshold * 100,
        thresholds.mae_relative_ratio,
    )
    logger.info(
        "ドリフトチェック: 実効HitRate閾値=%.1f%% (中央値-%s と上限の小さい方)",
        hit_rate_threshold * 100,
        thresholds.hit_rate_relative_margin,
    )
    triggered = selection.triggered
    # NF-303-3 の連続回数は閾値超えの割合が線以上の日だけ数える（#934・#1369）。
    # 再学習は割合に関わらず、閾値超えが1銘柄でもあれば下で回す
    share = selection.triggered_share
    warn = selection.n_evaluated > 0 and share >= thresholds.warn_share
    not_evaluated = None
    if selection.n_evaluated == 0:
        # 判定0銘柄を「ドリフトなし」と読み違えないよう書き分ける（#2784）
        not_evaluated = build_not_evaluated(len(summary), thresholds.min_samples, changed_at)
        logger.info(
            "ドリフトチェック: 判定0銘柄（境の後の採点が足りない）: "
            "採点が最小サンプル数=%s に届かない %s 銘柄 (production の版の境=%s, Warn=%s)",
            thresholds.min_samples,
            len(summary),
            changed_at,
            warn,
        )
    else:
        logger.info(
            "ドリフトチェック: 閾値超過 %s / 判定 %s 銘柄 (割合=%.1f%%, Warn の線=%.1f%%, Warn=%s)",
            len(triggered),
            selection.n_evaluated,
            share * 100,
            thresholds.warn_share * 100,
            warn,
        )
    if selection.n_evaluated == 0:
        # 見ていない日を「Warn でない日」と数えず、連続回数を据え置く（#2796）
        record_drift_warn_streak(warn, share, len(triggered), 0, not_evaluated=True)
    else:
        record_drift_warn_streak(warn, share, len(triggered), selection.n_evaluated)
    # その日の判定を results/drift_check に1日1件残す（#2050）。判定・再学習には効かない
    day_record = DriftCheckRecord(
        n_evaluated=int(selection.n_evaluated),
        n_triggered=len(triggered),
        triggered_share=float(share),
        warn_share=float(thresholds.warn_share),
        warn=bool(warn),
        mae_threshold=float(mae_threshold),
        hit_rate_threshold=float(hit_rate_threshold),
        not_evaluated=not_evaluated,
    )

    if triggered.empty:
        logger.info("ドリフトチェック: 閾値超過銘柄なし")
        day_record.triggered_symbols = []
        write_drift_check_record(day_record)
        return

    columns = ["market", "symbol", "mean_abs_error", "direction_accuracy"]
    ranked = triggered.sort_values("mean_abs_error", ascending=False)
    # 知らせの中身は外す前の上位 max_retrain_per_run 件のまま（#1331）
    notify = triggered
    if len(triggered) > max_retrain_per_run:
        logger.warning(
            "ドリフト検知: %s 銘柄が閾値超過 → MAEが悪い順に上位 %s 件のみ再学習",
            len(triggered),
            max_retrain_per_run,
        )
        notify = ranked.head(max_retrain_per_run)
    notify_list = notify[columns].to_dict("records")
    ranked_list = ranked[columns].to_dict("records")
    fresh_skipped = [s for s in ranked_list if _is_recently_retrained(s["market"], s["symbol"])]
    logger.info(
        "ドリフト再学習: 銘柄別モデルを直近%s日以内に更新した %s 銘柄を対象から除外",
        _RECENT_RETRAIN_DAYS,
        len(fresh_skipped),
    )
    skipped_keys = {(s["market"], s["symbol"]) for s in fresh_skipped}
    triggered_list = [s for s in ranked_list if (s["market"], s["symbol"]) not in skipped_keys][
        :max_retrain_per_run
    ]
    logger.warning("ドリフト検知: %s 銀柄が閾値超過 → 自動再学習開始", len(triggered_list))

    # Discord 通知（再学習開始前）
    try:
        from src.reporting.discord.discord_utils import send_drift_retrain_notification

        # 外す銘柄に印を付け、学び直す数と外す数を添える（#2434）。
        # 学び直す数は実際に学び直す数で書く（#2454）
        send_drift_retrain_notification(
            notify_list,
            mae_threshold,
            hit_rate_threshold,
            skipped_keys=skipped_keys,
            retrain_count=len(triggered_list),
        )
    except Exception as e:
        logger.error("ドリフト通知失敗: %s", e, exc_info=True)

    # 銘柄別モデル再学習
    from src.prediction.training_pipeline import train_models_for_symbol_task
    from src.watchlist.batch_runner import load_target_symbols

    all_tasks = {(t.market, t.symbol): t for t in load_target_symbols()}
    success_count = 0
    retrained_symbols: list = []
    retrain_started = read_timer() if triggered_list else None
    for sym in triggered_list:
        task = all_tasks.get((sym["market"], sym["symbol"]))
        if task is None:
            logger.warning(
                "ドリフト再学習: タスクが見つかりません (%s/%s)", sym["market"], sym["symbol"]
            )
            continue
        try:
            logger.info("ドリフト再学習開始: %s/%s", sym["market"], sym["symbol"])
            result = train_models_for_symbol_task(task)
            if result.get("status") == "success":
                success_count += 1
                retrained_symbols.append(sym)
            else:
                logger.warning(
                    f"ドリフト再学習スキップ/失敗 ({sym['market']}/{sym['symbol']}): "
                    f"{result.get('reason') or result.get('error') or result.get('status')}"
                )
        except Exception as e:
            logger.error(
                "ドリフト再学習失敗 (%s/%s): %s", sym["market"], sym["symbol"], e, exc_info=True
            )
    retrain_ended = read_timer() if triggered_list else None

    logger.info(
        "=== 日次ドリフトチェック完了: 再学習=%s/%s 件 ===", success_count, len(triggered_list)
    )
    day_record.fresh_skipped = len(fresh_skipped)
    day_record.retrain_targets = len(triggered_list)
    day_record.retrain_success = success_count
    day_record.retrain_seconds = elapsed_seconds(retrain_started, retrain_ended)
    day_record.triggered_symbols = build_triggered_symbols(
        ranked_list,
        fresh_skipped,
        triggered_list,
        retrained_symbols,
        mae_threshold,
        hit_rate_threshold,
        _symbol_hit_rate_lines(triggered, thresholds, hit_rate_threshold),
    )
    write_drift_check_record(day_record)

    # 特徴量除外提案通知（再学習成功銘柄の最新 Permutation Importance を通知）
    if retrained_symbols:
        try:
            from src.prediction.db import load_feature_exclusion_candidates
            from src.reporting.discord.discord_utils import send_feature_suggestion_notification

            feature_suggestions = []
            for sym in retrained_symbols:
                candidates = load_feature_exclusion_candidates(sym["market"], sym["symbol"])
                feature_suggestions.append(
                    {"market": sym["market"], "symbol": sym["symbol"], "candidates": candidates}
                )
            send_feature_suggestion_notification(feature_suggestions)
        except Exception as e:
            logger.error("特徴量除外提案通知失敗: %s", e, exc_info=True)
