"""週次スケジューラジョブ。

モデル学習・昇格・各種レポート・最適化・Walk-Forward 検証・
ウォッチリスト更新・DB メンテナンス・A/B 評価・ルール評価。
"""

from datetime import datetime
from typing import Any

from src.orchestration.job_errors import NonRetryableJobError
from src.orchestration.jobs.common import _is_first_week_of_month
from src.orchestration.jobs.index_strategies_stage import run_index_strategies_backtest_stage
from src.orchestration.jobs.scoring_stage import weekly_rule_scoring_stage
from src.orchestration.jobs.symbol_master_job import run_symbol_master_refresh
from src.orchestration.jobs.weekly_drift_marks import weekly_drift_marks, weekly_skewed_weeks
from src.orchestration.jobs.weekly_optimization import (  # noqa: F401  re-export（#2584）
    run_weekly_optimization,
)
from src.orchestration.jobs.weekly_training import (  # noqa: F401  re-export（#1295）
    run_weekly_training,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _load_accuracy_reports_for_weekly() -> list[dict] | None:
    """週報の基準の行のため、results/accuracy の採点の JSON を読む（#2403、非致命的）。

    読めないときは None を返し、週報は基準の行なしで送る。
    """
    try:
        from src.reporting.accuracy_trend import load_accuracy_reports
        from src.utils.data_path_utils import get_accuracy_results_dir

        return load_accuracy_reports(get_accuracy_results_dir())
    except Exception as e:
        logger.error("週報: 採点の JSON を読めず基準の行を省く: %s", e, exc_info=True)
        return None


def _record_weekly_review(
    week_start: str,
    summary: Any,
    diff_summary: Any,
    llm_review: str | None,
    changed_at: datetime | None = None,
    drift_df: Any = None,
) -> None:
    """講評と Claude に渡した要約の文を results/weekly_review に残す（#2936、非致命的）。

    書けなくても週報の送信とジョブの成否は変えない。drift_df は要注意の行の判定の表（#3878）。
    """
    try:
        from src.reporting.weekly_review_record import write_weekly_review_record

        write_weekly_review_record(
            week_start,
            summary,
            diff_summary,
            1,
            llm_review,
            changed_at=changed_at,
            drift_df=drift_df,
        )
    except Exception as e:
        logger.error("週報: 講評の記録を書けず: %s", e, exc_info=True)


def run_weekly_report():
    """
    週次パフォーマンスレポートを Discord に送信する。

    直近の予測精度サマリーを集計し、Discord Webhook へ通知することで
    モデルの劣化を早期検知する。

    本体の段か紙の週の成績が落ちた回も後の段を全部走らせ、最後に失敗にする（#1582）。

    Raises:
        NonRetryableJobError: 本体の段か紙の週の成績が失敗した回。すぐの呼び直しをせず、
            error の記録で補完の1回に任せる
    """
    failed_stages: list[str] = []
    logger.info("=== 週次レポート生成開始 ===")
    try:
        from datetime import timedelta
        from functools import partial

        from src.infrastructure.llm.factory import get_text_review_port
        from src.infrastructure.persistence.analytics_query import PostgresAnalyticsQuery
        from src.prediction.challenger_window import current_production_changed_at
        from src.prediction.db import (
            load_drift_summary,
            load_weekly_accuracy_summary,
            save_weekly_accuracy_snapshot,
        )
        from src.reporting.discord.discord_utils import send_weekly_report
        from src.reporting.drift_thresholds import DRIFT_RECENT_N
        from src.reporting.kpi import drop_stale_symbols
        from src.reporting.llm_review import generate_weekly_review
        from src.utils import japan_time

        analytics = PostgresAnalyticsQuery()
        # production の版の境より後の採点だけで数え、入れ替え前のモデルの採点を混ぜない。
        # 境が分からなければ絞らない。週の記録と前週比較は版をまたいだ推移なので絞らない（#2556）
        changed_at = current_production_changed_at()
        summary = load_drift_summary(
            horizon=1,
            model_name="production",
            raise_on_error=True,
            since=changed_at,
        )
        # 要注意の印と講評の要注意の行は、日次のドリフト検査・週次学習の後の警告と同じ
        # 直近 DRIFT_RECENT_N 件の表で判定する。全体平均・市場ごとの正解率は上の表のまま（#3878）
        drift_df = load_drift_summary(
            horizon=1,
            model_name="production",
            raise_on_error=True,
            since=changed_at,
            recent_n=DRIFT_RECENT_N,
        )

        # 直前に終わった JST の週の月曜を week_start として週次スナップショットを保存。
        # 直近 N 件の窓は週をまたいで重なるため、その週に予想した採点の行だけで
        # 集計する（#1023）。木曜の時点で当週の予想は採点が済んでいないため、
        # 全5回の採点が済んだ前の週で作る。コンテナは UTC のため JST の日付で決める（#1229）
        today = japan_time.now_jst().date()
        week_start_date = today - timedelta(days=today.weekday() + 7)
        week_start = week_start_date.isoformat()
        # 報告の週より後に予想していない銘柄（ウォッチリストから外れた銘柄）の古い採点を、
        # 全体平均正解率と要注意銘柄から外す。週の始まりは JST の 0 時を UTC にして比べる（#1350）
        week_start_utc = datetime.combine(week_start_date, datetime.min.time()) - timedelta(hours=9)
        summary = drop_stale_symbols(summary, week_start_utc)
        drift_df = drop_stale_symbols(drift_df, week_start_utc)
        week_summary = load_weekly_accuracy_summary(
            week_start, horizon=1, model_name="production", raise_on_error=True
        )
        save_weekly_accuracy_snapshot(week_start, week_summary)
        if week_summary.empty:
            _notify_empty_week_accuracy(week_start)
        # 前週比較は今週分を含むスナップショットで行うため、保存の後に読む
        snapshots = analytics.weekly_accuracy_snapshots(n_weeks=4)

        diff_summary = analytics.paper_real_diff_summary(recent_days=7)
        # Claude 講評（LLM_REVIEW_ENABLED=False の既定では None を返す・非致命的）
        llm_review = generate_weekly_review(
            summary,
            diff_summary=diff_summary,
            horizon=1,
            review_port=get_text_review_port(),
            changed_at=changed_at,
            drift_df=drift_df,
        )
        _record_weekly_review(week_start, summary, diff_summary, llm_review, changed_at, drift_df)
        drift_flagged, not_evaluated_line = weekly_drift_marks(drift_df, changed_at)
        # 判定0銘柄の週だけ行を渡し、判定した週の呼び方と文は今のまま（#3404）
        send = (
            send_weekly_report
            if not_evaluated_line is None
            else partial(send_weekly_report, drift_not_evaluated=not_evaluated_line)
        )
        # 月報と同じ物差しの片寄りの週を渡し、連続低下の警告を判定しない行に替える（#3647）
        skewed_weeks = weekly_skewed_weeks(horizon=1)
        if skewed_weeks:
            send = partial(send, skewed_weeks=skewed_weeks)
        send(
            accuracy_df=summary,
            horizon=1,
            diff_summary=diff_summary,
            snapshots_df=snapshots,
            llm_review=llm_review,
            accuracy_reports=_load_accuracy_reports_for_weekly(),
            drift_flagged=drift_flagged,
        )
        logger.info("=== 週次レポート送信完了 ===")
    except Exception as e:
        # スナップショットと前週比較が欠けた週を知らせ、後の段の後でジョブを失敗にする。
        # ここで投げ直すと後の段が走らないため、段の名前だけ残す（#1007・#1582）
        failed_stages.append("週のレポート本体")
        logger.error("週次レポート生成失敗: %s", e, exc_info=True)
        try:
            from src.reporting.discord.discord_utils import send_webhook_text

            send_webhook_text(f"❌ 週次レポート生成失敗\n{str(e)[:1000] or '不明'}")
        except Exception as notify_error:
            logger.error("週次レポートの失敗通知失敗: %s", notify_error, exc_info=True)

    # 外れ原因分析（非致命的）
    logger.info("外れ原因分析開始")
    try:
        from src.prediction.challenger_window import current_production_changed_at
        from src.prediction.db import load_top_prediction_misses
        from src.prediction.miss_analysis import run_miss_analysis_batch
        from src.reporting.discord.discord_utils import send_miss_analysis_summary

        # 入れ替え前のモデルの外れを今のモデルの SHAP で読まないよう、production の版の境より
        # 後の外れだけを読む。境が分からなければ絞らない（#2733）
        miss_df = load_top_prediction_misses(
            horizon=1,
            top_n=10,
            since_days=30,
            model_name="production",
            since=current_production_changed_at(),
        )
        analysis_results = run_miss_analysis_batch(miss_df)
        send_miss_analysis_summary(miss_df, analysis_results, since_days=30)
        logger.info("外れ原因分析完了")
    except Exception as e:
        logger.error("外れ原因分析失敗: %s", e, exc_info=True)

    if not run_weekly_paper_results():
        failed_stages.append("紙の週の成績")

    if failed_stages:
        # 知らせは各段で済んでいる。やり直すと同じ段と同じ知らせを重ねるため NonRetryable にする。
        # 補完の回は同じ週を上書きで書き直す（#1582）
        raise NonRetryableJobError(f"週のレポートの段が失敗した: {'、'.join(failed_stages)}")


def _notify_empty_week_accuracy(week_start: str) -> None:
    """週の精度の記録が0行だった週を知らせる。送れなくてもレポートの段を止めない（#1582）。

    読み込みは通っており、補完しても同じ0行を読むのでジョブの失敗にはしない。
    """
    logger.warning("週の精度の記録が0行: week_start=%s", week_start)
    try:
        from src.reporting.discord.discord_utils import send_webhook_text

        send_webhook_text(
            f"⚠️ 週の精度の記録が0行\n{week_start} の週は採点の行が無く、記録を保存していない"
        )
    except Exception as notify_error:
        logger.error("週の精度の0行の通知失敗: %s", notify_error, exc_info=True)


def _send_paper_weekly_summary(path: str, send: Any) -> None:
    """書けた週のファイルを読み、市場ごとの週の成績を1通送る（#3011、非致命的）。"""
    try:
        import json

        from src.reporting.paper_weekly_summary import format_paper_weekly_summary

        with open(path, encoding="utf-8") as f:
            send(format_paper_weekly_summary(json.load(f)))
    except Exception as e:
        logger.error("紙の売買の週の成績の知らせ失敗: %s", e, exc_info=True)


def run_weekly_paper_results() -> bool:
    """紙の売買の週の成績を results/paper/YYYY-Www.json に書き、前の3週を見直す（#812・#1695）。

    見直しても欠けが残る週は Discord へ知らせるが、この回の成否には入れない。
    例外は出さず、成否を返す。失敗の回のジョブの失敗は run_weekly_report が決める（#1582）。

    Returns:
        書き出しの処理が例外なく終わったら True、落ちたら False
    """
    logger.info("紙の売買の週の成績の書き出し開始")
    try:
        import os

        from src.backtest.metrics import fetch_benchmark_returns
        from src.infrastructure.yfinance_market_data_adapter import YFinanceMarketDataAdapter
        from src.reporting.discord.discord_utils import send_webhook_text
        from src.trading.paper_drawdown import default_benchmark_close_loader
        from src.trading.paper_equity import write_paper_weekly_results
        from src.utils import japan_time
        from src.utils.data_path_utils import get_results_dir

        # コンテナは UTC のため、日本時間の日付で直前に終わった週を決める（#919）
        path = write_paper_weekly_results(
            japan_time.now_jst().date(),
            fetch_benchmark_returns,
            os.path.join(get_results_dir(), "paper"),
            notify=send_webhook_text,
            benchmark_close_loader=default_benchmark_close_loader,
            # 核の allocation の評価額の終値の取得（#3660）
            market_data_port=YFinanceMarketDataAdapter(),
        )
        if path:
            _send_paper_weekly_summary(path, send_webhook_text)
        return True
    except Exception as e:
        # 週の成績が欠けた週を知らせ、成否を返す。ここで投げ直すとすぐの呼び直しで
        # 週のレポートを2回送るため、失敗は呼び出し側が NonRetryable で扱う（#999・#1582）
        logger.error("紙の売買の週の成績の書き出し失敗: %s", e, exc_info=True)
        try:
            from src.reporting.discord.discord_utils import send_webhook_text

            send_webhook_text(f"❌ 紙の売買の週の成績の書き出し失敗\n{str(e)[:1000] or '不明'}")
        except Exception as notify_error:
            logger.error("紙の売買の週の成績の失敗通知失敗: %s", notify_error, exc_info=True)
        return False


def run_weekly_walk_forward_report():
    """
    週次実行: Walk-Forward 比較レポート生成

    標準条件（source=file, n_splits=5）で全銘柄を再検証し、
    前回スナップショットとの差分レポートを保存する。
    """
    logger.info("=== 週次 Walk-Forward 比較レポート開始 ===")
    try:
        from src.backtest.walk_forward_report import run_walk_forward_comparison_report
        from src.watchlist.batch_runner import load_target_symbols

        tasks = load_target_symbols()
        result = run_walk_forward_comparison_report(
            tasks,
            model_type="XGBoostModel",
            source="file",
            n_splits=5,
            threshold=0.0,
            fee_rate=0.001,
            # slippage は渡さず市場別の既定（US 5bps・JP 10bps）を当てる（#993）
        )
    except Exception as e:
        # 全体が落ちた回は失敗と知らせたうえで投げ直し、run_job に error と記録させる（#986）
        logger.error("Walk-Forward 比較レポート生成失敗: %s", e, exc_info=True)
        try:
            from src.reporting.discord.discord_utils import send_walk_forward_report_failure

            send_walk_forward_report_failure(str(e))
        except Exception as notify_error:
            logger.error("Walk-Forward レポート失敗通知失敗: %s", notify_error, exc_info=True)
        raise

    logger.info(
        "=== 週次 Walk-Forward 比較レポート完了: " "success=%s failed=%s total=%s ===",
        result.get("success"),
        result.get("failed"),
        result.get("total"),
    )

    # Discord 完了通知（本体が終わった回だけ。対象0銘柄は ⚠️ の題になる）
    try:
        from src.reporting.discord.discord_utils import send_walk_forward_report_completion

        send_walk_forward_report_completion(result)
    except Exception as e:
        logger.error("Walk-Forward レポート通知失敗: %s", e, exc_info=True)


def run_weekly_watchlist_refresh():
    """
    週次実行: ウォッチリスト自動更新

    指数構成銘柄（S&P500 / 日経225）をWikipediaから取得し、
    watchlist.json を差分更新する。
    上場廃止確認済み銘柄を除外し、新規追加銘柄を組み込む。
    """
    logger.info("=== 週次ウォッチリスト更新開始 ===")
    try:
        from src.reporting.discord.discord_utils import send_watchlist_update_report
        from src.watchlist.manager import run_watchlist_refresh

        diffs = run_watchlist_refresh()
        send_watchlist_update_report(diffs)
        logger.info("=== 週次ウォッチリスト更新完了 ===")
    except Exception as e:
        logger.error("ウォッチリスト更新失敗: %s", e, exc_info=True)


def run_weekly_db_maintenance() -> None:
    """
    週次 DB メンテナンス（土曜 03:00）: retention → VACUUM (ANALYZE) を実行する。

    実行内容:
        1. retention  — 診断ログの古い行を削除（各グループ最新は保持）
        2. （月初週のみ）VACUUM (ANALYZE) — 肥大化・統計情報の陳腐化を防ぐ
           （日常的な肥大化対策は Postgres の autovacuum に委ねる）
        3. 銘柄マスタ（symbol_master）の社名を JPX 一覧から埋め直す（#1080）
    実行後にサイズ・所要時間を Discord 通知し、サイズが閾値超なら警告する。
    """
    import time
    from datetime import datetime, timezone

    from config.settings import DB_COMPACT_ENABLED, DB_LOG_RETENTION_DAYS, DB_SIZE_ALERT_GB
    from src.orchestration.jobs.db_maintenance_record import (
        fetch_top_tables,
        write_db_maintenance_record,
    )
    from src.reporting.discord.discord_utils import (
        send_db_maintenance_completion,
        send_webhook_text,
    )
    from src.utils.db import _db_connection
    from src.utils.db.compact import vacuum_database
    from src.utils.db.retention import purge_old_training_logs

    logger.info("=== 週次 DB メンテナンス開始 ===")
    now = datetime.now(timezone.utc)

    def _db_size_mb() -> float:
        try:
            with _db_connection() as con:
                row = con.execute("SELECT pg_database_size(current_database())").fetchone()
            return (row[0] if row else 0) / (1024 * 1024)
        except Exception as e:
            logger.warning("DB サイズ取得に失敗: %s", e)
            return 0.0

    def _db_top_tables() -> list[dict[str, Any]] | None:
        # 大きい表の上位を記録だけに残す（#2737）。つながりが開けなくても None で続ける
        try:
            with _db_connection() as con:
                return fetch_top_tables(con)
        except Exception as e:
            logger.warning("大きい表の上位の取得に失敗: %s", e)
            return None

    size_before = _db_size_mb()
    start = time.monotonic()
    error_msg = None
    deleted: dict[str, int] | None = None
    vacuumed = False

    try:
        with _db_connection() as con:
            # 1. retention: 診断ログの古い行を削除（肥大化の主因対策。各グループ最新は保持）
            deleted = purge_old_training_logs(con, DB_LOG_RETENTION_DAYS)
            total_deleted = sum(deleted.values())
            logger.info(
                "週次 DB メンテナンス: retention 削除 %d 行 (%s)",
                total_deleted,
                deleted,
            )
        logger.info("週次 DB メンテナンス: retention 完了")

        # 2. 月初週のみVACUUM（ANALYZE）で肥大化を回収する。
        if DB_COMPACT_ENABLED and _is_first_week_of_month(now):
            logger.info("月初週のためVACUUM (ANALYZE) を実行します")
            vacuum_database()
            vacuumed = True
            logger.info("VACUUM (ANALYZE) 完了")
    except Exception as e:
        logger.error("週次 DB メンテナンス失敗: %s", e, exc_info=True)
        error_msg = str(e)

    elapsed = time.monotonic() - start
    size_after = _db_size_mb()
    top_tables = _db_top_tables()
    logger.info(
        "=== 週次 DB メンテナンス完了: %.1f 秒, %.2f MB → %.2f MB ===",
        elapsed,
        size_before,
        size_after,
    )
    write_db_maintenance_record(
        size_before, size_after, deleted, vacuumed, elapsed, error_msg, top_tables=top_tables
    )
    # 銘柄マスタ（社名）を JPX 一覧から埋め直す。落ちても WARNING で戻り、通知は続ける（#1080）
    run_symbol_master_refresh()

    try:
        send_db_maintenance_completion(
            elapsed_seconds=elapsed,
            size_before_mb=size_before,
            size_after_mb=size_after,
            error=error_msg,
            deleted_rows=deleted,
            vacuumed=vacuumed,
        )
        # サイズ監視: 閾値超なら警告
        size_after_gb = size_after / 1024
        if error_msg is None and size_after_gb > DB_SIZE_ALERT_GB:
            send_webhook_text(
                f"⚠️ DB サイズ警告: {size_after_gb:,.1f} GB が閾値 {DB_SIZE_ALERT_GB:,.1f} GB を超えています。"
                f"\nretention 設定や肥大化テーブルを確認してください。"
            )
    except Exception as e:
        logger.error("DB メンテナンス通知失敗: %s", e, exc_info=True)

    # 指数の流れの戦略の長い期間のバックテスト。30日以内の結果があれば流さず、落ちても
    # WARNING で戻る（#2227）
    run_index_strategies_backtest_stage()


def run_weekly_shadow_evaluation() -> None:
    """
    週次実行: A/Bテスト（シャドーモード）評価

    production / challenger 両モデルの Hit Rate / Sharpe を比較し、
    challenger_wins=True のとき Discord に昇格候補を通知する。

    手動承認後に promote_challenger_to_production() を実行することで
    challenger を本番モデルへ昇格させることができる。
    """
    logger.info("=== 週次 A/Bテスト評価開始 ===")
    result: dict = {}
    try:
        from src.prediction.shadow_evaluation import evaluate_shadow_models

        result = evaluate_shadow_models()
        logger.info(
            "A/Bテスト評価完了: challenger_wins=%s (prod_hit=%s, chal_hit=%s)",
            result["challenger_wins"],
            result["production_hit_rate"],
            result["challenger_hit_rate"],
        )
    except Exception as e:
        logger.error("A/Bテスト評価失敗: %s", e, exc_info=True)
        return

    try:
        from src.reporting.discord.discord_utils import send_shadow_evaluation_notification

        send_shadow_evaluation_notification(result)
    except Exception as e:
        logger.error("A/Bテスト評価通知失敗: %s", e, exc_info=True)

    logger.info("=== 週次 A/Bテスト評価完了 ===")


def run_weekly_rule_evaluation() -> None:
    """
    週次実行（日曜 02:00）: 全銘柄 × 全ルールをバックテストし
    「最優秀ルール」を DuckDB に保存する。

    期間は既定で実行日までの直近 RULE_EVAL_YEARS 年（config/execution.py）。
    判定基準: 勝率 50% 以上 AND 純利益プラス
    完了後 Discord に評価サマリーを通知し、評価の失敗があればジョブを失敗にする（#1087）。
    """
    from config.execution import RULE_EVAL_END, RULE_EVAL_MARKET, RULE_EVAL_START, RULE_EVAL_YEARS
    from src.orchestration.jobs.rule_evaluation import (
        finish_rule_evaluation,
        rule_evaluation_window,
    )
    from src.utils.japan_time import now_jst

    logger.info("=== 週次ルール評価開始 ===")
    market = RULE_EVAL_MARKET
    backtest_start, backtest_end = rule_evaluation_window(
        now_jst().date(), RULE_EVAL_YEARS, RULE_EVAL_START, RULE_EVAL_END
    )
    logger.info("評価期間: %s → %s", backtest_start, backtest_end)

    try:
        from src.backtest.rule_selector import evaluate_all_symbols

        summary = evaluate_all_symbols(
            market=market,
            backtest_start=backtest_start,
            backtest_end=backtest_end,
        )
        logger.info(
            "=== 週次ルール評価完了: 有効=%s/%s 銘柄 ===",
            summary["effective"],
            summary["evaluated"],
        )
    except Exception as e:
        logger.error("週次ルール評価失敗: %s", e, exc_info=True)
        raise

    weekly_rule_scoring_stage(market, now_jst().date())
    finish_rule_evaluation(summary, market)
