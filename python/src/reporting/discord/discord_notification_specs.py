"""Discord 通知仕様の定義。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NotificationSpec:
    """通知のタイトルと色を保持する。"""

    title: str
    color: int


COLOR_SUCCESS = 0x00FF00
COLOR_ERROR = 0xFF0000
COLOR_INFO = 0x00BFFF
COLOR_WARNING = 0xFF9900
COLOR_CAUTION = 0xFFAA00

ALLOCATION_REBALANCE_COMPLETION = NotificationSpec("💰 配分戦略 建玉更新", COLOR_SUCCESS)
REGIME_LEVERAGE_ENTRY = NotificationSpec("📈 レジームレバレッジ戦略（紙）: 建てた", COLOR_INFO)
REGIME_LEVERAGE_EXIT = NotificationSpec("📉 レジームレバレッジ戦略（紙）: 決済した", COLOR_WARNING)
DAILY_PIPELINE_COMPLETION = NotificationSpec("✅ 日次パイプライン完了", COLOR_SUCCESS)
DAILY_PIPELINE_ERROR = NotificationSpec("❌ 日次パイプライン失敗", COLOR_ERROR)
WEEKLY_TRAINING_COMPLETION = NotificationSpec("✅ 週次モデル学習完了", COLOR_SUCCESS)
DAILY_ORDER_COMPLETION = NotificationSpec("✅ 自動発注完了", COLOR_INFO)
DAILY_ORDER_STOPPED = NotificationSpec("⚠️ 自動発注停止", COLOR_WARNING)
DAILY_SETTLE_COMPLETION = NotificationSpec("✅ 約定処理完了", COLOR_INFO)
OPTIMIZATION_COMPLETION = NotificationSpec("✅ 週次バックテスト最適化完了", COLOR_SUCCESS)
OPTIMIZATION_COMPLETION_WITH_ERRORS = NotificationSpec(
    "✅ 週次バックテスト最適化完了", COLOR_CAUTION
)
OPTIMIZATION_ERROR = NotificationSpec("❌ 週次バックテスト最適化失敗", COLOR_ERROR)
FACTORY_ERROR = NotificationSpec("❌ 戦略ファクトリー夜間バッチ失敗", COLOR_ERROR)
WALK_FORWARD_REPORT_COMPLETION = NotificationSpec("✅ Walk-Forward 比較レポート完了", COLOR_SUCCESS)
WALK_FORWARD_REPORT_WITH_ERRORS = NotificationSpec(
    "⚠️ Walk-Forward 比較レポート完了", COLOR_CAUTION
)
WALK_FORWARD_REPORT_EMPTY = NotificationSpec(
    "⚠️ Walk-Forward 比較レポート: 対象0銘柄", COLOR_WARNING
)
WALK_FORWARD_REPORT_ERROR = NotificationSpec("❌ Walk-Forward 比較レポート失敗", COLOR_ERROR)
DB_MAINTENANCE_COMPLETION = NotificationSpec("✅ DB メンテナンス完了", COLOR_SUCCESS)
DB_MAINTENANCE_ERROR = NotificationSpec("❌ DB メンテナンス失敗", COLOR_ERROR)
DB_BACKUP_COMPLETION = NotificationSpec("✅ DB バックアップ完了", COLOR_SUCCESS)
DB_BACKUP_ERROR = NotificationSpec("❌ DB バックアップ失敗", COLOR_ERROR)
MONTHLY_REPORT_COMPLETION = NotificationSpec("📊 月次レポート生成完了", COLOR_INFO)
PRE_CLOSE_ALERT = NotificationSpec("📋 引け前ポジション再評価", COLOR_INFO)
MORNING_MARKET_VIEW = NotificationSpec("🌅 朝の目線（日本株）", COLOR_INFO)
SHADOW_EVALUATION_CHALLENGER_WINS = NotificationSpec(
    "🏆 A/Bテスト: Challenger 昇格候補", COLOR_WARNING
)
SHADOW_EVALUATION_NO_WINNER = NotificationSpec("ℹ️ A/Bテスト: 評価完了", COLOR_INFO)
HIT_RATE_DRIFT_ALERT = NotificationSpec("⚠️ モデルドリフト検知: Hit Rate 低下", COLOR_WARNING)
BACKTEST_PROMOTION_WON = NotificationSpec("🏆 バックテスト: 候補の勝ち", COLOR_SUCCESS)
BACKTEST_PROMOTION_LOST = NotificationSpec("ℹ️ バックテスト: 候補の負け", COLOR_INFO)
BACKTEST_PROMOTION_NOT_COMPARABLE = NotificationSpec(
    "⚠️ バックテスト: 比べが成り立たない", COLOR_WARNING
)
BACKTEST_PROMOTION_FAILED = NotificationSpec("❌ バックテスト: 評価の失敗", COLOR_ERROR)
BACKTEST_PROMOTION_SKIPPED = NotificationSpec("⚠️ バックテスト: 見送り", COLOR_WARNING)
BACKTEST_PROMOTION_SWAP = NotificationSpec("🔁 バックテスト: 候補を本番に入れ替え", COLOR_WARNING)
BACKTEST_PROMOTION_ROLLBACK = NotificationSpec("⏪ バックテスト: 見張りで元に戻した", COLOR_WARNING)
BACKTEST_PROMOTION_WATCH_KEPT = NotificationSpec(
    "ℹ️ バックテスト: 見張りを終えた（戻さない）", COLOR_INFO
)
BACKTEST_PROMOTION_WATCH_WAITING = NotificationSpec(
    "⚠️ バックテスト: 見張りが判定を待っている（飛ばした日が多い）", COLOR_WARNING
)
BACKTEST_PROMOTION_STALE_FEATURES = NotificationSpec(
    "⚠️ バックテスト: 仮の入れ替えが特徴量の待ちで続けて飛んでいる", COLOR_WARNING
)


def get_daily_order_spec(*, trading_stopped: bool) -> NotificationSpec:
    return DAILY_ORDER_STOPPED if trading_stopped else DAILY_ORDER_COMPLETION


def get_optimization_spec(*, failed: int) -> NotificationSpec:
    return OPTIMIZATION_COMPLETION_WITH_ERRORS if failed > 0 else OPTIMIZATION_COMPLETION


def get_walk_forward_report_spec(*, failed_count: int, total_count: int) -> NotificationSpec:
    # 対象が0銘柄の回は何も検証していないため、成功の題にしない（#986）
    if total_count <= 0:
        return WALK_FORWARD_REPORT_EMPTY
    return WALK_FORWARD_REPORT_WITH_ERRORS if failed_count > 0 else WALK_FORWARD_REPORT_COMPLETION
