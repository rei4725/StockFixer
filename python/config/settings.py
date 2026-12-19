"""
アプリケーション設定値の一元管理

pydantic-settings の BaseSettings で env 変数を型安全に読み込み、
パース失敗・型不正は起動時に即時例外で fail させる。

既存コードとの互換のため、`from config.settings import MAX_DAILY_LOSS_RATE`
のような module-level 定数アクセスを維持する。

純粋なON/OFFの機能フラグ（真偽値）は `config/feature_flags.py` に分離している。
安全性に直結する数値パラメータ・秘密情報（APIキー・トークン）はこのファイル側に残す。
"""

import os
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from config.env_source import dotenv_path
from config.feature_flags import flags
from config.trading_policy import KELLY_CAP as _KELLY_CAP

# リスクの上限のコードの既定。悪い値を受けたとき、環境から読んだ値ではなくここへ戻す（#2274）
DEFAULT_MAX_DAILY_LOSS_RATE: float = 0.02
DEFAULT_MAX_POSITION_RATE: float = 0.10


class Settings(BaseSettings):
    """環境変数から読み込まれるアプリケーション設定。"""

    model_config = SettingsConfigDict(
        env_file=dotenv_path(),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=True,
    )

    # ---------- リスク管理（risk_manager.py） ----------
    # 有限の 0 以下で日次損失ガードを無効にするため、範囲は risk_manager で見る（#2274）
    MAX_DAILY_LOSS_RATE: float = Field(default=DEFAULT_MAX_DAILY_LOSS_RATE)
    # nan・inf・0 以下・1 を超える値は起動時に落とす（#2274）
    MAX_POSITION_RATE: float = Field(
        default=DEFAULT_MAX_POSITION_RATE, gt=0.0, le=1.0, allow_inf_nan=False
    )
    MAX_CONSECUTIVE_LOSSES: int = Field(default=3)
    MAX_POSITIONS: int = Field(default=10)
    # None は KELLY_CAP の半分。nan・inf・0 以下・1 を超える値は起動時に落とす（#2288）
    HALF_KELLY: Optional[float] = Field(default=None, gt=0.0, le=1.0, allow_inf_nan=False)
    # optimal_params.json の stop_loss_pct が無い・null の銘柄の損切りの線（#880）。0 で使わない
    DEFAULT_STOP_LOSS_PCT: float = Field(default=0.08, ge=0.0, lt=1.0)

    # ---------- 自動発注（order_execution_pipeline.py） ----------
    MIN_CHANGE_RATIO: float = Field(default=0.003)
    BUY_THRESHOLD: float = Field(default=0.005)
    SELL_THRESHOLD: float = Field(default=-0.005)
    # 0 で新規を出さない。負の値は head(-n) で上限が外れるため起動時に落とす（#2288）
    MAX_ORDERS_PER_RUN: int = Field(default=5, ge=0)
    MAX_SECTOR_POSITIONS: int = Field(default=3)
    LIMIT_ORDER_AVG_VOLUME_THRESHOLD: int = Field(default=500_000)
    LIMIT_ORDER_SPREAD_PROXY_THRESHOLD: float = Field(default=0.01)
    LIMIT_ORDER_PRICE_BUFFER: float = Field(default=0.001)
    LIMIT_ORDER_LOOKBACK_DAYS: int = Field(default=5)
    EARNINGS_MASK_WINDOW_DAYS: int = Field(default=3)
    FEATURE_SELECTION_DROP_RATIO: float = Field(default=0.2)
    FEATURE_SELECTION_MIN_FEATURES: int = Field(default=10)
    PERMUTATION_IMPORTANCE_REPEATS: int = Field(default=5)
    FEATURE_SELECTION_PROTECT_TOP_SHAP: int = Field(default=10)

    # ---------- ペーパートレード（paper_broker.py） ----------
    PAPER_INITIAL_BALANCE: float = Field(default=1_000_000.0)
    # ---------- 口座アプリ（段2。設計: ai-company の specs/2026-10-23-account-app-design.md） ----------
    # URL とトークンの両方があるときだけ口座アプリを呼ぶ。トークンは python/.env に人間が置く
    ACCOUNT_GATEWAY_URL: str = Field(default="")
    ACCOUNT_GATEWAY_TOKEN: str = Field(default="")
    ACCOUNT_GATEWAY_TIMEOUT_SECONDS: float = Field(default=10.0)

    # ---------- 配分戦略ペーパートレード（trading/allocation_strategy） ----------
    ALLOCATION_STRATEGY_TQQQ_SYMBOL: str = Field(default="TQQQ")
    ALLOCATION_STRATEGY_BOND_SYMBOL: str = Field(default="SHY")
    ALLOCATION_STRATEGY_TQQQ_RATIO: float = Field(default=0.8)
    ALLOCATION_STRATEGY_INITIAL_CAPITAL: float = Field(default=100_000.0)
    ALLOCATION_STRATEGY_REBALANCE_YEARS: int = Field(default=2)

    # ---------- レジームレバレッジ戦略ペーパートレード（trading/regime_leverage_strategy） ----------
    REGIME_LEVERAGE_SYMBOL: str = Field(default="SPY")
    # 週の判定・固定 1.0 で最大の落ち込みを -35% 前後の線の内に入れる（#3631）
    REGIME_LEVERAGE_RATIO: float = Field(default=1.0)
    REGIME_LEVERAGE_INITIAL_CAPITAL_JPY: float = Field(default=1_000_000.0)
    REGIME_LEVERAGE_MARGIN_MAINTENANCE: float = Field(default=0.20)
    REGIME_LEVERAGE_INITIAL_STOP_ATR_MULT: float = Field(default=3.0)
    REGIME_LEVERAGE_INTEREST_ANNUAL: float = Field(default=0.030)
    REGIME_LEVERAGE_SLIPPAGE_PCT: float = Field(default=0.001)

    # ---------- 相関リスク管理（correlation_risk.py） ----------
    CORRELATION_ENC_THRESHOLD: float = Field(default=2.0)
    CORRELATION_WINDOW_DAYS: int = Field(default=20)
    CORRELATION_PAIRWISE_THRESHOLD: float = Field(default=0.7)
    CORRELATION_PAIRWISE_WINDOW_DAYS: int = Field(default=60)

    # ---------- DB メンテナンス / retention（scheduler.run_weekly_db_maintenance） ----------
    # 診断ログ（shap_values / feature_selection_log）の保持日数。
    # これより古い行は週次メンテで削除する（各グループの最新は常に保持）。
    DB_LOG_RETENTION_DAYS: int = Field(default=30)
    # 週次メンテ後の DB ファイルサイズがこの GB を超えたら Discord に警告する。
    DB_SIZE_ALERT_GB: float = Field(default=20.0)

    # ---------- Claude トレーダー（claude_agent.py） ----------
    CLAUDE_TRADER_MODEL: str = Field(default="claude-opus-4-7")
    CLAUDE_TRADER_THINKING_BUDGET: int = Field(default=5000)
    CLAUDE_TRADER_MAX_TOKENS: int = Field(default=8192)

    # ---------- Claude 週次レビュー講評（reporting/llm_review.py） ----------
    # 週次レポートに Claude が生成した総評を添える。既定無効で安全にロールアウトする。
    LLM_REVIEW_MODEL: str = Field(default="claude-opus-4-8")
    LLM_REVIEW_MAX_TOKENS: int = Field(default=1024)

    # ---------- Claude バックテスト批判レビュー（backtest/critical_review.py） ----------
    # Claude にバックテスト方法論・設定を批判的レビューさせ、欠陥を Issue 草案 JSON 化する。
    # 既定無効。読み取り専用（コード変更・発注に非関与）。
    BACKTEST_REVIEW_MODEL: str = Field(default="claude-opus-4-8")
    BACKTEST_REVIEW_MAX_TOKENS: int = Field(default=4096)

    # ---------- Claude 仮説単位レビュー（backtest/hypothesis_review.py） ----------
    # 戦略ファクトリーのゲート通過仮説1件ごとに Claude が過学習/偶然性リスクを評価する。
    # 既定無効。読み取り専用（ゲート判定・コード変更・発注には一切関与しない）。
    FACTORY_HYPOTHESIS_REVIEW_MODEL: str = Field(default="claude-opus-4-8")
    FACTORY_HYPOTHESIS_REVIEW_MAX_TOKENS: int = Field(default=2048)

    # ---------- Claudeルール生成（backtest/claude_rule_generator.py） ----------
    # 既定無効。夜間バッチでClaudeに新しいTradingRule実装を発想させ、Dockerサンドボックス
    # で隔離実行してから既存の戦略ファクトリーのゲートに通す。ゲート合格分のみIssue化され、
    # 人間のPRレビューを経て初めて本番反映される（Claudeは合否判定・本番反映に一切関与しない）。
    FACTORY_CLAUDE_RULEGEN_MODEL: str = Field(default="claude-opus-4-8")
    FACTORY_CLAUDE_RULEGEN_MAX_TOKENS: int = Field(default=4096)
    FACTORY_CLAUDE_RULEGEN_COUNT: int = Field(default=3)
    # ゲート判定への修復リトライは行わない。静的検査違反・実行時例外・応答JSON不正のみ対象。
    FACTORY_CLAUDE_RULEGEN_MAX_REPAIR_ATTEMPTS: int = Field(default=2)
    # サンドボックス実行設定。イメージ・メモリ・CPU は sandbox-runner 側の環境変数で決まる。
    # TIMEOUT は本体の HTTP クライアントの待ち時間にだけ使う（実際の制限は runner の
    # SANDBOX_TIMEOUT_SECONDS）。
    FACTORY_SANDBOX_TIMEOUT_SECONDS: int = Field(default=120)
    # 本体がコンテナの中からホストの Docker でサンドボックスを起動する構成では、本体の
    # /tmp のパスをホストの Docker は解決できない（#757）。本体とサンドボックスの双方が
    # 同じ実体を見られる名前付きボリュームを経由させる。両方未設定ならホスト実行とみなし
    # 一時ディレクトリを bind mount する（パスが一致するため）。
    FACTORY_SANDBOX_SHARE_DIR: str = Field(default="")  # 本体内のマウント先
    FACTORY_SANDBOX_SHARE_VOLUME: str = Field(default="")  # ホストの Docker が知るボリューム名
    FACTORY_SANDBOX_RUNNER_URL: str = Field(
        default=""
    )  # sandbox-runner の URL（例 http://sandbox-runner:8700）

    # ---------- 戦略ファクトリー自動昇格ループ: 昇格記録（orchestration/jobs/periodic.py） ----------
    # 既定無効。マージ検知ジョブはこのフラグが true になるまで一切のGitHub API呼び出しを行わない。
    GITHUB_TOKEN: str = Field(default="")
    GITHUB_REPO: str = Field(default="rei4725/StockFixer")

    # ---------- Claude テスト穴埋めボット（quality/test_gap_review.py） ----------
    # coverage の未カバー行を Claude に渡し不足テストの追加案を Issue 草案 JSON 化する。
    # 既定無効。読み取り専用（テストコードは生成せず Issue 草案のみ）。
    TEST_GAP_MODEL: str = Field(default="claude-opus-4-8")
    TEST_GAP_MAX_TOKENS: int = Field(default=4096)
    TEST_GAP_MAX_FILES: int = Field(default=5)
    TEST_GAP_MIN_COVERAGE: float = Field(default=80.0)
    # CLI argv 上限（Windows 32,767 文字）対策のプロンプト文字数バジェット
    TEST_GAP_CONTEXT_CHAR_BUDGET: int = Field(default=16000)

    # ---------- LLM バックエンド選択（infrastructure/llm/factory.py） ----------
    # "sdk": anthropic SDK（ANTHROPIC_API_KEY 従量課金・既定）
    # "cli": Claude Code CLI（Pro/Max サブスク認証・CLAUDE_CODE_OAUTH_TOKEN）
    LLM_BACKEND: str = Field(default="sdk")
    CLAUDE_CLI_BINARY: str = Field(default="claude")
    CLAUDE_CLI_TIMEOUT_SECONDS: int = Field(default=180)

    # ---------- モデルドリフト監視（R-274） ----------
    DRIFT_ALERT_WEEKS: int = Field(default=4)
    DRIFT_ALERT_THRESHOLD: float = Field(default=0.05)

    # ---------- 予測並列化（#266） ----------
    PREDICTION_MAX_WORKERS: int = Field(default=max(1, (os.cpu_count() or 2) // 2))

    # ---------- 予測レンジクリップ（ATR ベース） ----------
    # 予測変化率の絶対値がこの倍率 × ATR/現在価格 を超えたら丸める。
    PREDICTION_ATR_CLIP_MULTIPLIER: float = Field(default=3.0)

    # ---------- 日次データ取得の失敗判定（orchestration/jobs/daily.py [1/6]） ----------
    # 取得のスキップ+エラーが対象銘柄数のこの割合を超えた日は CRITICAL の失敗にし、
    # 古い特徴量での予測保存を止める（#811）。
    # nan や 1 以上では `>` の比べがいつも偽になり止めが黙って外れるので、起動時に落とす（#2289）。
    DAILY_FETCH_MAX_UNAVAILABLE_RATIO: float = Field(
        default=0.5, ge=0.0, lt=1.0, allow_inf_nan=False
    )

    # ---------- スケジューラリトライ設定 ----------
    SCHEDULER_MAX_RETRIES: int = Field(default=3)
    SCHEDULER_RETRY_BASE_WAIT_SECONDS: float = Field(default=30.0)

    # ---------- 出来高フィルター（signal_generator.py） ----------
    VOLUME_FILTER_WINDOW_DAYS: int = Field(default=20)
    VOLUME_FILTER_MULTIPLIER: float = Field(default=1.5)

    # ---------- センチメント特徴量（R-404） ----------
    SENTIMENT_LOOKBACK_DAYS: int = Field(default=30)

    # ---------- 足の止まりの判定（#815） ----------
    # 差分の足が空で、DB の最新の足があるべき最新の営業日より平日でこの日数を超えて古ければ、
    # 特徴量を作らずスキップする。祝日の分の余裕を取る
    STALE_BARS_MAX_WEEKDAYS: int = Field(default=3)

    # ---------- バックテストのデフォルトスリッページ（#494・片道率） ----------
    # 流動性差を反映: 米大型株はタイト、日本株はやや広い。
    DEFAULT_SLIPPAGE_US: float = Field(default=0.0005)  # 5bps
    DEFAULT_SLIPPAGE_JP: float = Field(default=0.0010)  # 10bps

    # ---------- 外部死活監視 healthchecks.io（#496） ----------
    # ping キーが空文字の間は heartbeat ping は完全に no-op（開発・テストで安全）。
    HEALTHCHECKS_PING_KEY: str = Field(default="")
    HEALTHCHECKS_BASE_URL: str = Field(default="https://hc-ping.com")

    # ---------- 戦略ファクトリー（#369 Phase 1） ----------
    FACTORY_NIGHTLY_BUDGET: int = Field(default=10)
    FACTORY_LOOKBACK_YEARS: int = Field(default=2)
    FACTORY_N_WINDOWS: int = Field(default=8)
    FACTORY_GATE_MIN_TRADES: int = Field(default=30)
    FACTORY_GATE_MIN_TRADES_PER_SYMBOL: int = Field(
        default=3
    )  # 少取引銘柄の Sharpe は発散するため集計から除外する（#625）
    FACTORY_GATE_MIN_EFFECTIVE_SYMBOLS: int = Field(
        default=20
    )  # 有効銘柄がこの数未満なら極端な集中とみなし不合格（#625）
    FACTORY_GATE_MIN_DSR: float = Field(default=0.95)
    FACTORY_GATE_MAX_PBO: float = Field(
        default=0.5
    )  # バッチ診断の閾値（per-hypothesis ゲートではない）
    FACTORY_GATE_MAX_DRAWDOWN: float = Field(default=-0.25)
    FACTORY_GATE_CHAMPION_MIN_Z: float = Field(
        default=1.645
    )  # チャンピオンとの Sharpe 差の検定 z 値の下限（片側 5%）。点推定の比較では同等の候補が約半数通った


settings = Settings()

# ---------------------------------------------------------------------------
# 後方互換: 既存コードは `from config.settings import XXX` で import している
# ため、Settings インスタンスの値を module-level 定数として再エクスポートする。
# ---------------------------------------------------------------------------

MAX_DAILY_LOSS_RATE: float = settings.MAX_DAILY_LOSS_RATE
MAX_POSITION_RATE: float = settings.MAX_POSITION_RATE
MAX_CONSECUTIVE_LOSSES: int = settings.MAX_CONSECUTIVE_LOSSES
MAX_POSITIONS: int = settings.MAX_POSITIONS
DEFAULT_STOP_LOSS_PCT: float = settings.DEFAULT_STOP_LOSS_PCT
HALF_KELLY: float = settings.HALF_KELLY if settings.HALF_KELLY is not None else _KELLY_CAP / 2

MIN_CHANGE_RATIO: float = settings.MIN_CHANGE_RATIO
BUY_THRESHOLD: float = settings.BUY_THRESHOLD
SELL_THRESHOLD: float = settings.SELL_THRESHOLD
MAX_ORDERS_PER_RUN: int = settings.MAX_ORDERS_PER_RUN
MAX_SECTOR_POSITIONS: int = settings.MAX_SECTOR_POSITIONS
LIMIT_ORDER_AVG_VOLUME_THRESHOLD: int = settings.LIMIT_ORDER_AVG_VOLUME_THRESHOLD
LIMIT_ORDER_SPREAD_PROXY_THRESHOLD: float = settings.LIMIT_ORDER_SPREAD_PROXY_THRESHOLD
LIMIT_ORDER_PRICE_BUFFER: float = settings.LIMIT_ORDER_PRICE_BUFFER
LIMIT_ORDER_LOOKBACK_DAYS: int = settings.LIMIT_ORDER_LOOKBACK_DAYS
EARNINGS_MASK_WINDOW_DAYS: int = settings.EARNINGS_MASK_WINDOW_DAYS
FEATURE_SELECTION_DROP_RATIO: float = settings.FEATURE_SELECTION_DROP_RATIO
FEATURE_SELECTION_MIN_FEATURES: int = settings.FEATURE_SELECTION_MIN_FEATURES
PERMUTATION_IMPORTANCE_REPEATS: int = settings.PERMUTATION_IMPORTANCE_REPEATS
FEATURE_SELECTION_PROTECT_TOP_SHAP: int = settings.FEATURE_SELECTION_PROTECT_TOP_SHAP

PAPER_INITIAL_BALANCE: float = settings.PAPER_INITIAL_BALANCE
ACCOUNT_GATEWAY_URL: str = settings.ACCOUNT_GATEWAY_URL
ACCOUNT_GATEWAY_TOKEN: str = settings.ACCOUNT_GATEWAY_TOKEN
ACCOUNT_GATEWAY_TIMEOUT_SECONDS: float = settings.ACCOUNT_GATEWAY_TIMEOUT_SECONDS

ALLOCATION_STRATEGY_TQQQ_SYMBOL: str = settings.ALLOCATION_STRATEGY_TQQQ_SYMBOL
ALLOCATION_STRATEGY_BOND_SYMBOL: str = settings.ALLOCATION_STRATEGY_BOND_SYMBOL
ALLOCATION_STRATEGY_TQQQ_RATIO: float = settings.ALLOCATION_STRATEGY_TQQQ_RATIO
ALLOCATION_STRATEGY_INITIAL_CAPITAL: float = settings.ALLOCATION_STRATEGY_INITIAL_CAPITAL
ALLOCATION_STRATEGY_REBALANCE_YEARS: int = settings.ALLOCATION_STRATEGY_REBALANCE_YEARS

REGIME_LEVERAGE_SYMBOL: str = settings.REGIME_LEVERAGE_SYMBOL
REGIME_LEVERAGE_RATIO: float = settings.REGIME_LEVERAGE_RATIO
REGIME_LEVERAGE_INITIAL_CAPITAL_JPY: float = settings.REGIME_LEVERAGE_INITIAL_CAPITAL_JPY
REGIME_LEVERAGE_MARGIN_MAINTENANCE: float = settings.REGIME_LEVERAGE_MARGIN_MAINTENANCE
REGIME_LEVERAGE_INITIAL_STOP_ATR_MULT: float = settings.REGIME_LEVERAGE_INITIAL_STOP_ATR_MULT
REGIME_LEVERAGE_INTEREST_ANNUAL: float = settings.REGIME_LEVERAGE_INTEREST_ANNUAL
REGIME_LEVERAGE_SLIPPAGE_PCT: float = settings.REGIME_LEVERAGE_SLIPPAGE_PCT

ENABLE_SHORT_SIDE: bool = flags.ENABLE_SHORT_SIDE
ACCOUNT_SHADOW: bool = flags.ACCOUNT_SHADOW

CORRELATION_ENC_THRESHOLD: float = settings.CORRELATION_ENC_THRESHOLD
CORRELATION_WINDOW_DAYS: int = settings.CORRELATION_WINDOW_DAYS
CORRELATION_PAIRWISE_THRESHOLD: float = settings.CORRELATION_PAIRWISE_THRESHOLD
CORRELATION_PAIRWISE_WINDOW_DAYS: int = settings.CORRELATION_PAIRWISE_WINDOW_DAYS

CLAUDE_TRADER_ENABLED: bool = flags.CLAUDE_TRADER_ENABLED
CLAUDE_TRADER_MODEL: str = settings.CLAUDE_TRADER_MODEL
CLAUDE_TRADER_THINKING_BUDGET: int = settings.CLAUDE_TRADER_THINKING_BUDGET
CLAUDE_TRADER_MAX_TOKENS: int = settings.CLAUDE_TRADER_MAX_TOKENS

LLM_REVIEW_ENABLED: bool = flags.LLM_REVIEW_ENABLED
LLM_REVIEW_MODEL: str = settings.LLM_REVIEW_MODEL
LLM_REVIEW_MAX_TOKENS: int = settings.LLM_REVIEW_MAX_TOKENS

BACKTEST_REVIEW_ENABLED: bool = flags.BACKTEST_REVIEW_ENABLED
BACKTEST_REVIEW_MODEL: str = settings.BACKTEST_REVIEW_MODEL
BACKTEST_REVIEW_MAX_TOKENS: int = settings.BACKTEST_REVIEW_MAX_TOKENS

FACTORY_HYPOTHESIS_REVIEW_ENABLED: bool = flags.FACTORY_HYPOTHESIS_REVIEW_ENABLED
FACTORY_HYPOTHESIS_REVIEW_MODEL: str = settings.FACTORY_HYPOTHESIS_REVIEW_MODEL
FACTORY_HYPOTHESIS_REVIEW_MAX_TOKENS: int = settings.FACTORY_HYPOTHESIS_REVIEW_MAX_TOKENS

FACTORY_CLAUDE_RULEGEN_ENABLED: bool = flags.FACTORY_CLAUDE_RULEGEN_ENABLED
FACTORY_CLAUDE_RULEGEN_MODEL: str = settings.FACTORY_CLAUDE_RULEGEN_MODEL
FACTORY_CLAUDE_RULEGEN_MAX_TOKENS: int = settings.FACTORY_CLAUDE_RULEGEN_MAX_TOKENS
FACTORY_CLAUDE_RULEGEN_COUNT: int = settings.FACTORY_CLAUDE_RULEGEN_COUNT
FACTORY_CLAUDE_RULEGEN_MAX_REPAIR_ATTEMPTS: int = (
    settings.FACTORY_CLAUDE_RULEGEN_MAX_REPAIR_ATTEMPTS
)
FACTORY_SANDBOX_TIMEOUT_SECONDS: int = settings.FACTORY_SANDBOX_TIMEOUT_SECONDS
FACTORY_SANDBOX_SHARE_DIR: str = settings.FACTORY_SANDBOX_SHARE_DIR
FACTORY_SANDBOX_SHARE_VOLUME: str = settings.FACTORY_SANDBOX_SHARE_VOLUME
FACTORY_SANDBOX_RUNNER_URL: str = settings.FACTORY_SANDBOX_RUNNER_URL

GITHUB_TOKEN: str = settings.GITHUB_TOKEN
GITHUB_REPO: str = settings.GITHUB_REPO
STRATEGY_PROMOTION_CHECK_ENABLED: bool = flags.STRATEGY_PROMOTION_CHECK_ENABLED

TEST_GAP_ENABLED: bool = flags.TEST_GAP_ENABLED
TEST_GAP_MODEL: str = settings.TEST_GAP_MODEL
TEST_GAP_MAX_TOKENS: int = settings.TEST_GAP_MAX_TOKENS
TEST_GAP_MAX_FILES: int = settings.TEST_GAP_MAX_FILES
TEST_GAP_MIN_COVERAGE: float = settings.TEST_GAP_MIN_COVERAGE
TEST_GAP_CONTEXT_CHAR_BUDGET: int = settings.TEST_GAP_CONTEXT_CHAR_BUDGET

LLM_BACKEND: str = settings.LLM_BACKEND
CLAUDE_CLI_BINARY: str = settings.CLAUDE_CLI_BINARY
CLAUDE_CLI_TIMEOUT_SECONDS: int = settings.CLAUDE_CLI_TIMEOUT_SECONDS

DRIFT_ALERT_WEEKS: int = settings.DRIFT_ALERT_WEEKS
DRIFT_ALERT_THRESHOLD: float = settings.DRIFT_ALERT_THRESHOLD

PREDICTION_MAX_WORKERS: int = settings.PREDICTION_MAX_WORKERS
PREDICTION_ATR_CLIP_MULTIPLIER: float = settings.PREDICTION_ATR_CLIP_MULTIPLIER
DAILY_FETCH_MAX_UNAVAILABLE_RATIO: float = settings.DAILY_FETCH_MAX_UNAVAILABLE_RATIO
SCHEDULER_MAX_RETRIES: int = settings.SCHEDULER_MAX_RETRIES
SCHEDULER_RETRY_BASE_WAIT_SECONDS: float = settings.SCHEDULER_RETRY_BASE_WAIT_SECONDS
VOLUME_FILTER_WINDOW_DAYS: int = settings.VOLUME_FILTER_WINDOW_DAYS
VOLUME_FILTER_MULTIPLIER: float = settings.VOLUME_FILTER_MULTIPLIER
AUTO_PROMOTE_MODEL: bool = flags.AUTO_PROMOTE_MODEL
SENTIMENT_LOOKBACK_DAYS: int = settings.SENTIMENT_LOOKBACK_DAYS
STALE_BARS_MAX_WEEKDAYS: int = settings.STALE_BARS_MAX_WEEKDAYS
DEFAULT_SLIPPAGE_US: float = settings.DEFAULT_SLIPPAGE_US
DEFAULT_SLIPPAGE_JP: float = settings.DEFAULT_SLIPPAGE_JP
DB_LOG_RETENTION_DAYS: int = settings.DB_LOG_RETENTION_DAYS
DB_COMPACT_ENABLED: bool = flags.DB_COMPACT_ENABLED
DB_SIZE_ALERT_GB: float = settings.DB_SIZE_ALERT_GB

HEALTHCHECKS_PING_KEY: str = settings.HEALTHCHECKS_PING_KEY
HEALTHCHECKS_BASE_URL: str = settings.HEALTHCHECKS_BASE_URL

FACTORY_ENABLED: bool = flags.FACTORY_ENABLED
FACTORY_NIGHTLY_BUDGET: int = settings.FACTORY_NIGHTLY_BUDGET
FACTORY_LOOKBACK_YEARS: int = settings.FACTORY_LOOKBACK_YEARS
FACTORY_N_WINDOWS: int = settings.FACTORY_N_WINDOWS
FACTORY_GATE_MIN_TRADES: int = settings.FACTORY_GATE_MIN_TRADES
FACTORY_GATE_MIN_TRADES_PER_SYMBOL: int = settings.FACTORY_GATE_MIN_TRADES_PER_SYMBOL
FACTORY_GATE_MIN_EFFECTIVE_SYMBOLS: int = settings.FACTORY_GATE_MIN_EFFECTIVE_SYMBOLS
FACTORY_GATE_MIN_DSR: float = settings.FACTORY_GATE_MIN_DSR
FACTORY_GATE_MAX_PBO: float = settings.FACTORY_GATE_MAX_PBO
FACTORY_GATE_MAX_DRAWDOWN: float = settings.FACTORY_GATE_MAX_DRAWDOWN
FACTORY_GATE_CHAMPION_MIN_Z: float = settings.FACTORY_GATE_CHAMPION_MIN_Z
