"""月次・夜間スケジューラジョブ。

月次 KPI レポートと戦略ファクトリー夜間バッチ。
"""

import os
from dataclasses import asdict
from typing import TYPE_CHECKING, Optional, Sequence

import pandas as pd

from src.utils.logger import get_logger

if TYPE_CHECKING:
    from src.trading.regime_leverage_strategy.types import RegimeLeverageDecision

logger = get_logger(__name__)


_MIN_EQUITY_POINTS = 5
# 月報の紙の配分戦略の節は最初の記録から今日までで測る。系列の始まりは最初の記録の日と
# 今日 - days の遅いほうなので、記録のどれよりも長い日数を渡す（#3658）
_ALLOCATION_FULL_HISTORY_DAYS = 36500


def _allocation_equity_full_history() -> pd.Series:
    """紙の配分戦略の、最初の記録から今日までの日次の評価額（月報の節の読み手）。"""
    from src.infrastructure.yfinance_market_data_adapter import YFinanceMarketDataAdapter
    from src.trading.allocation_strategy.equity import get_allocation_equity_curve

    return get_allocation_equity_curve(
        YFinanceMarketDataAdapter(), days=_ALLOCATION_FULL_HISTORY_DAYS
    )


def _label_with_start_date(label: str, series: pd.Series) -> str:
    """系列自身の開始日をラベルに付与する（運用開始日が系列ごとに異なるため）。"""
    start = series.dropna().index[0].strftime("%Y-%m-%d")
    return f"{label} (since {start})"


def _build_monthly_equity_series(
    paper_equity: pd.Series,
    allocation_equity: pd.Series,
    benchmark: Optional[pd.Series],
    deposits: Sequence[tuple[pd.Timestamp, float]] = (),
    regime_leverage_equity: Optional[pd.Series] = None,
) -> dict[str, pd.Series]:
    """月次損益曲線チャート用の系列 dict を組み立てる。

    各系列は運用開始日が異なるため、正規化は開始来推移として扱い、ラベルに
    開始日を明記して読者が誤って絶対水準を比較しないようにする。
    データ点数が少ない系列（運用開始直後）はノイズとして除外する。
    Paper Trading の線は入金の段差を外した時間加重の系列にする（#2039）。
    紙のレジームレバレッジ戦略の線（#3077）は日本時間の日ごとの最後の行の評価額で、日次の行は
    安値で測った評価額のため、保有中の日は終値で測るより低めに出る。

    前提: paper_equity は呼び出し元（run_monthly_report_job）で
    len(equity.dropna()) >= _MIN_EQUITY_POINTS を確認済みであること。
    """
    from src.trading.paper_cash_events import time_weighted_equity

    paper_line = time_weighted_equity(paper_equity, deposits)
    series: dict[str, pd.Series] = {_label_with_start_date("Paper Trading", paper_line): paper_line}
    if allocation_equity is not None and len(allocation_equity.dropna()) >= _MIN_EQUITY_POINTS:
        series[_label_with_start_date("Allocation Bot", allocation_equity)] = allocation_equity
    if (
        regime_leverage_equity is not None
        and len(regime_leverage_equity.dropna()) >= _MIN_EQUITY_POINTS
    ):
        label = _label_with_start_date("Regime Leverage", regime_leverage_equity)
        series[label] = regime_leverage_equity
    if benchmark is not None and len(benchmark.dropna()) >= _MIN_EQUITY_POINTS:
        series[_label_with_start_date("S&P 500", benchmark)] = benchmark
    return series


def run_monthly_report_job() -> None:
    """
    月次実行（毎月1日 03:00）: 月次KPIレポートを生成・保存・Discord通知する。

    手順:
        1. Walk-Forward KPI を集計（Net Return / MDD / Sharpe）
        2. Hit Rate / Avg Slippage を集計
        3. paper/real 乖離・ドリフト状況を含む Markdown を results/monthly/ に保存
        4. Discord に通知
    """
    from config.settings import DRIFT_ALERT_THRESHOLD, DRIFT_ALERT_WEEKS
    from src.backtest.index_strategies_report import RESULTS_SUBDIR
    from src.infrastructure.persistence.analytics_query import PostgresAnalyticsQuery
    from src.prediction.baseline_metrics import baseline_metrics
    from src.prediction.challenger_window import (
        current_challenger_trained_at,
        current_production_changed_at,
    )
    from src.prediction.drift_monitor import check_weekly_hit_rate_drift
    from src.reporting.discord.discord_utils import send_monthly_report_notification
    from src.reporting.monthly import run_monthly_report, save_monthly_report_to_file
    from src.reporting.paper_roundtrips import load_paper_roundtrip_orders
    from src.trading.paper_equity import _default_split_loader
    from src.trading.paper_equity_loaders import recording_split_loader
    from src.trading.regime_leverage_strategy import repository as regime_leverage_repository
    from src.utils.data_path_utils import get_results_dir
    from src.utils.db import get_readonly_connection

    def _drift_checker():
        return check_weekly_hit_rate_drift(weeks=DRIFT_ALERT_WEEKS, threshold=DRIFT_ALERT_THRESHOLD)

    def _roundtrip_orders() -> pd.DataFrame:
        con = get_readonly_connection()
        try:
            return load_paper_roundtrip_orders(con)
        finally:
            con.close()

    def _roundtrip_split_loader(unadjusted: list[str]):
        return recording_split_loader(_default_split_loader, unadjusted)

    logger.info("=== 月次レポート生成開始 ===")
    try:
        analytics = PostgresAnalyticsQuery()
        summary = run_monthly_report(analytics=analytics)
        report_path = save_monthly_report_to_file(
            summary,
            drift_checker=_drift_checker,
            analytics=analytics,
            baseline_fn=baseline_metrics,
            # 閾値超過銘柄数は production の版の境より後の採点だけで数え、日次のドリフト検査と
            # 揃える。境が分からなければ絞らない（#2576）
            drift_since=current_production_changed_at(),
            # 市場別の challenger の節は今の challenger の版の境より後の行だけで数え、日次の
            # 採点の JSON と揃える。境が分からなければ絞らない（#3433）
            challenger_since=current_challenger_trained_at(),
            # 紙の往復の道別の節。reporting は trading を import できないので読み手を渡す（#3012）
            roundtrip_orders_loader=_roundtrip_orders,
            roundtrip_split_loader=_roundtrip_split_loader,
            # 紙のレジームレバレッジ戦略の節。同じく読み手を渡す（#3140）
            regime_leverage_rows_loader=regime_leverage_repository.load_regime_leverage_log,
            # 指数の流れの戦略のバックテストの節。reporting は backtest を import しないので、
            # 結果の置き場を渡す（#3347）
            index_strategies_dir=os.path.join(get_results_dir(), RESULTS_SUBDIR),
            # 紙の配分戦略の節。reporting は trading を import できないので読み手を渡す（#3658）
            allocation_equity_loader=_allocation_equity_full_history,
        )
        logger.info("=== 月次レポート保存完了: %s ===", report_path)
    except Exception as e:
        logger.error("月次レポート生成失敗: %s", e, exc_info=True)
        raise

    try:
        send_monthly_report_notification(
            target_month=summary.target_month,
            net_return=summary.net_return,
            max_drawdown=summary.max_drawdown,
            sharpe_ratio=summary.sharpe_ratio,
            hit_rate=summary.hit_rate,
            avg_slippage=summary.avg_slippage,
            symbol_count=summary.symbol_count,
            report_path=report_path,
        )
    except Exception as e:
        logger.error("月次レポート通知失敗: %s", e, exc_info=True)

    _send_monthly_equity_chart(summary.target_month)

    logger.info("=== 月次レポート完了 ===")


def _send_monthly_equity_chart(target_month: str) -> None:
    """損益曲線比較チャート（Paper Trading / 配分戦略Bot / S&P500）を生成して送信する。

    NON_CRITICAL: 失敗しても月次レポートは成立するため、例外はここで飲んでログに残す。
    """
    try:
        import os

        from src.infrastructure.yfinance_market_data_adapter import YFinanceMarketDataAdapter
        from src.market_data.backtest_adapter import BacktestMarketDataAdapter
        from src.reporting.discord.discord_utils import send_webhook_file
        from src.reporting.equity_chart import build_equity_chart, write_equity_csv
        from src.reporting.regime_leverage_trend import build_regime_leverage_equity_series
        from src.trading.allocation_strategy.equity import get_allocation_equity_curve
        from src.trading.paper_cash_events import load_cash_events
        from src.trading.paper_equity import get_paper_equity_curve
        from src.trading.regime_leverage_strategy.repository import load_regime_leverage_log
        from src.utils.data_path_utils import get_results_dir

        equity = get_paper_equity_curve(days=180)
        if len(equity.dropna()) < _MIN_EQUITY_POINTS:
            logger.info("エクイティ系列が不足のため損益曲線チャートをスキップ")
        else:
            start = equity.index[0].strftime("%Y-%m-%d")
            end = equity.index[-1].strftime("%Y-%m-%d")
            benchmark = None
            try:
                bench_df = BacktestMarketDataAdapter().download("^GSPC", start=start, end=end)
                if bench_df is not None and not bench_df.empty and "Close" in bench_df.columns:
                    benchmark = bench_df["Close"]
            except Exception as e:
                logger.warning("S&P500 取得失敗（エクイティのみ描画）: %s", e)

            try:
                allocation_equity = get_allocation_equity_curve(
                    YFinanceMarketDataAdapter(), days=180
                )
            except Exception as e:
                logger.warning("配分戦略エクイティ取得失敗（Paper/S&P500のみ描画）: %s", e)
                allocation_equity = pd.Series(dtype=float)

            # 紙のレジームレバレッジ戦略の線（#3077）。読めなければその線だけ落とす
            regime_leverage_equity: Optional[pd.Series] = None
            try:
                regime_leverage_equity = build_regime_leverage_equity_series(
                    load_regime_leverage_log(since=pd.Timestamp(start).to_pydatetime())
                )
            except Exception as e:
                logger.warning("レジームレバレッジの評価額の取得失敗（その線を外して描画）: %s", e)

            chart_dir = os.path.join(get_results_dir(), "monthly")
            os.makedirs(chart_dir, exist_ok=True)
            chart_path = os.path.join(chart_dir, f"{target_month}_equity.png")
            # 評価額は入金を含むため、図の線は入金の段差を外す（#2039）
            series = _build_monthly_equity_series(
                equity,
                allocation_equity,
                benchmark,
                deposits=load_cash_events(raise_on_error=True),
                regime_leverage_equity=regime_leverage_equity,
            )
            build_equity_chart(
                series,
                chart_path,
                title="Paper Trading vs Allocation Bot vs Regime Leverage vs S&P 500",
            )
            # 図と同じ系列を数字でも残す（#2647）。失敗しても図の送信は続ける
            try:
                write_equity_csv(series, os.path.join(chart_dir, f"{target_month}_equity.csv"))
            except Exception as e:
                logger.warning("損益曲線の系列の CSV 書き込み失敗: %s", e, exc_info=True)
            send_webhook_file(chart_path, title="📈 ペーパートレード損益曲線比較（直近180日）")
            logger.info("損益曲線チャート送信完了: %s", chart_path)
    except Exception as e:
        logger.error("損益曲線チャート生成失敗: %s", e, exc_info=True)


def run_nightly_strategy_factory(
    force: bool = False,
    market: Optional[str] = None,
    budget: Optional[int] = None,
    seed: Optional[int] = None,
) -> None:
    """
    毎日実行 (05:00): 戦略ファクトリー夜間バッチ（#369 Phase 1）

    ルール組合せ仮説をサンプリング → 窓分割バックテスト評価 → 過学習ゲート →
    合格仮説のみ results/factory/reports/ へ不変 JSON レポートを出力する。
    Issue 起票は IssueAgent（--factory-intake）の責務。

    Args:
        force: True なら FACTORY_ENABLED=false でも実行（CLI 手動実行用）
        market: 対象マーケット。None なら jp/us を日替わり交互
        budget: 仮説数。None なら FACTORY_NIGHTLY_BUDGET
        seed: サンプラーシード。None なら日付ベース
    """
    from datetime import datetime

    from config.settings import (
        FACTORY_ENABLED,
        FACTORY_LOOKBACK_YEARS,
        FACTORY_N_WINDOWS,
        FACTORY_NIGHTLY_BUDGET,
    )

    if not FACTORY_ENABLED and not force:
        logger.info(
            "戦略ファクトリーはスキップ（FACTORY_ENABLED=false。手動実行は run_strategy_factory.py）"
        )
        return

    if market is None:
        # jp/us を日替わり交互（通日の偶奇）
        market = "jp" if datetime.now().timetuple().tm_yday % 2 == 0 else "us"
    if budget is None:
        budget = FACTORY_NIGHTLY_BUDGET

    logger.info("=== 戦略ファクトリー夜間バッチ開始: market=%s budget=%s ===", market, budget)
    result = None
    try:
        from src.backtest.factory import run_factory_batch
        from src.infrastructure.llm.factory import get_text_review_port
        from src.watchlist.batch_runner import load_target_symbols

        tasks = load_target_symbols()
        symbols = [t.symbol for t in tasks if t.market == market]
        if not symbols:
            logger.warning("対象銘柄なしのため中止: market=%s", market)
            return

        result = run_factory_batch(
            market=market,
            symbols=symbols,
            budget=budget,
            lookback_years=FACTORY_LOOKBACK_YEARS,
            n_windows=FACTORY_N_WINDOWS,
            seed=seed,
            review_port=get_text_review_port(),
        )
        logger.info(
            "=== 戦略ファクトリー完了: 評価=%s 合格=%s ===",
            len(result.candidates),
            len(result.passed),
        )
    except Exception as e:
        # 落ちた回は失敗と知らせたうえで投げ直し、run_job に error と記録させる（#1284）
        logger.error("戦略ファクトリー失敗: %s", e, exc_info=True)
        try:
            from src.reporting.discord.discord_utils import send_factory_failure

            send_factory_failure(market=market, error=str(e))
        except Exception as notify_error:
            logger.error("戦略ファクトリー失敗通知失敗: %s", notify_error, exc_info=True)
        raise

    # Discord 完了通知
    try:
        from src.reporting.discord.discord_utils import send_factory_completion

        if result is not None:
            best = max(result.candidates, key=lambda e: e.sharpe_ratio, default=None)
            send_factory_completion(
                market=market,
                evaluated=len(result.candidates),
                passed=len(result.passed),
                champion_sharpe=result.champion_sharpe,
                pbo=result.pbo,
                best_label=best.hypothesis.label if best else "-",
                best_sharpe=best.sharpe_ratio if best else 0.0,
                report_hashes=[e.hypothesis.hypothesis_hash for e in result.passed],
            )
    except Exception as e:
        logger.error("戦略ファクトリー通知失敗: %s", e, exc_info=True)


_FACTORY_LABELS = frozenset({"strategy-factory", "strategy-factory-idea"})


def run_strategy_promotion_check(force: bool = False) -> None:
    """
    2時間ごと実行: マージ済み戦略ファクトリー由来 PR を検出し strategy_promotions に記録する。

    Args:
        force: True なら STRATEGY_PROMOTION_CHECK_ENABLED=false でも実行（CLI 手動実行用）
    """
    from datetime import datetime, timedelta

    from config.settings import STRATEGY_PROMOTION_CHECK_ENABLED
    from src.backtest.promotion_detection import (
        extract_closing_issue_numbers,
        extract_factory_hash,
        load_gate_baseline,
    )
    from src.utils.db.strategy_promotions import promotion_exists, save_strategy_promotion
    from src.utils.github_api import get_issue, list_recently_merged_pull_requests

    if not STRATEGY_PROMOTION_CHECK_ENABLED and not force:
        logger.info("戦略昇格チェックはスキップ（STRATEGY_PROMOTION_CHECK_ENABLED=false）")
        return

    logger.info("=== 戦略昇格チェック開始 ===")
    detected: list[dict] = []
    try:
        since = datetime.now().astimezone() - timedelta(days=7)
        prs = list_recently_merged_pull_requests(since=since)
        for pr in prs:
            if promotion_exists(pr["number"]):
                continue
            for issue_number in extract_closing_issue_numbers(pr["body"]):
                try:
                    issue = get_issue(issue_number)
                except Exception as e:
                    logger.warning("Issue取得失敗: #%s: %s", issue_number, e)
                    continue
                if not _FACTORY_LABELS.intersection(issue["labels"]):
                    continue
                hypothesis_hash = extract_factory_hash(issue["title"])
                if hypothesis_hash is None:
                    continue
                baseline = load_gate_baseline(hypothesis_hash)
                if baseline is None:
                    logger.warning("baseline未発見のためスキップ: hash=%s", hypothesis_hash)
                    continue
                save_strategy_promotion(
                    pr_number=pr["number"],
                    merge_commit_hash=pr["merge_commit_sha"],
                    rule_or_feature_id=hypothesis_hash,
                    pre_promotion_baseline=baseline,
                )
                detected.append(
                    {
                        "pr_number": pr["number"],
                        "rule_or_feature_id": hypothesis_hash,
                        "pre_promotion_baseline": baseline,
                    }
                )
                break  # 1PRにつき1件のみ記録（複数Issueをcloseする稀なPRは最初の一致のみ）
        logger.info("=== 戦略昇格チェック完了: 新規検出=%s ===", len(detected))
    except Exception as e:
        logger.error("戦略昇格チェック失敗: %s", e, exc_info=True)
        return

    for d in detected:
        try:
            from src.reporting.discord.discord_utils import send_strategy_promotion_detected

            send_strategy_promotion_detected(**d)
        except Exception as e:
            logger.error("戦略昇格通知失敗: %s", e, exc_info=True)


def run_allocation_rebalance_job() -> None:
    """
    配分戦略(TQQQ 80% / 短期債 20%目安、約2年ごとリバランス)のペーパートレードを実行する。

    ON/OFFフラグは設けない。自動実行させない安全装置は run_scheduler.py の
    SCHEDULE_CONFIG 側（auto_schedule: False）にあり、実行するかどうかは
    --run-now allocation_rebalance を叩く人間の判断に委ねる。
    """
    logger.info("=== 配分戦略 実行開始 ===")
    try:
        from src.infrastructure.yfinance_market_data_adapter import YFinanceMarketDataAdapter
        from src.trading.allocation_strategy.service import run_allocation_rebalance

        outcome = run_allocation_rebalance(YFinanceMarketDataAdapter())
    except Exception as e:
        logger.error("配分戦略の実行に失敗しました: %s", e, exc_info=True)
        raise
    logger.info("=== 配分戦略 実行完了 ===")

    if outcome is None:
        return

    try:
        from src.reporting.discord.discord_utils import send_allocation_rebalance_report

        send_allocation_rebalance_report(**asdict(outcome))
    except Exception as e:
        logger.error("配分戦略通知失敗: %s", e, exc_info=True)


def _notify_regime_leverage(decision: Optional["RegimeLeverageDecision"]) -> None:
    """建てた・決済した回だけ Discord に知らせる。送れなくてもジョブは止めない（#3078）。"""
    if decision is None or decision.action == "noop":
        return
    try:
        from src.reporting.discord.notifications_regime_leverage import (
            send_regime_leverage_report,
        )

        send_regime_leverage_report(
            action=decision.action,
            reason=decision.reason,
            shares=decision.shares,
            spy_price_usd=decision.spy_price_usd,
            usdjpy_rate=decision.usdjpy_rate,
            equity_now_jpy=decision.equity_now_jpy,
            equity_at_entry_jpy=decision.equity_at_entry_jpy,
            stop_price_jpy=decision.stop_price_jpy,
            maintenance_ratio=decision.maintenance_ratio,
        )
    except Exception as e:
        logger.error("レジームレバレッジ戦略の通知失敗: %s", e, exc_info=True)


def run_regime_leverage_weekly_job() -> None:
    """
    レジームレバレッジ戦略(STRATEGY.md 7章、SPY・倍率は REGIME_LEVERAGE_RATIO・円建て)の
    週次判定(レジーム転換・新規エントリー)を実行する。
    """
    logger.info("=== レジームレバレッジ戦略(週次) 実行開始 ===")
    try:
        from src.infrastructure.yfinance_market_data_adapter import YFinanceMarketDataAdapter
        from src.trading.regime_leverage_strategy.service import run_regime_leverage_weekly_check

        decision = run_regime_leverage_weekly_check(YFinanceMarketDataAdapter())
        logger.info(
            "レジームレバレッジ戦略(週次): action=%s reason=%s",
            decision.action,
            decision.reason,
        )
    except Exception as e:
        logger.error("レジームレバレッジ戦略(週次)の実行に失敗しました: %s", e, exc_info=True)
        raise
    logger.info("=== レジームレバレッジ戦略(週次) 実行完了 ===")
    _notify_regime_leverage(decision)


def run_regime_leverage_daily_margin_job() -> None:
    """
    レジームレバレッジ戦略の日次判定(初期損切り・マージンコール)を実行する。
    未保有の場合は何もしない。
    """
    logger.info("=== レジームレバレッジ戦略(日次) 実行開始 ===")
    try:
        from src.infrastructure.yfinance_market_data_adapter import YFinanceMarketDataAdapter
        from src.trading.regime_leverage_strategy.service import (
            run_regime_leverage_daily_margin_check,
        )

        decision = run_regime_leverage_daily_margin_check(YFinanceMarketDataAdapter())
        if decision is not None:
            logger.info(
                "レジームレバレッジ戦略(日次): action=%s reason=%s maintenance_ratio=%s",
                decision.action,
                decision.reason,
                decision.maintenance_ratio,
            )
    except Exception as e:
        logger.error("レジームレバレッジ戦略(日次)の実行に失敗しました: %s", e, exc_info=True)
        raise
    logger.info("=== レジームレバレッジ戦略(日次) 実行完了 ===")
    _notify_regime_leverage(decision)
