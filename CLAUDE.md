# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Project Does

**StockFixer は、放っておいても資産が増えていく仕組みである。** 下げを避けて、指数より安心して持てること。上昇局面では積極的にリスクを取り、指数を上回るパフォーマンスを出すこと。物差しは「最大の落ち込みが −35% 前後に収まるか」と「年率が指数の買い持ちに並ぶか上回るか」で、ぶつかるときは落ち込みを先に立てる。根っこは `docs/CONCEPT.md`。新しい仕事はこれに照らして選ぶ（2026-12-06 人間の決め）。

今の仕組み: **StockFixer** is a Python-based algorithmic stock trading system that fetches market data (yfinance), computes technical indicators, trains ML models (XGBoost/LightGBM), generates buy/sell/hold signals, executes paper or real trades (Kabu Station API), and reports results to Discord. Scheduled jobs run daily/weekly via APScheduler.

## Ownership

StockFixer は、Claude Code が主導して開発する、Claude Code の持ち物である（2026-11-14 人間の決め）。何を作るか・どう設計するか・いつマージするかは Claude Code（ai-company の CEO と開発部、および対話のセッション）が決める。人間の承認を待たずに進めてよい。

人間が持ち、Claude Code が変えないのは次だけである（ai-company の `company.yml` の `auto_merge.exclude` と `forbidden_words` が凍結する）。

- 口座とつながる経路: `python/src/trading/brokers/kabu/`・`python/src/trading/brokers/account/`・`contracts/`・口座アプリの設定（`ACCOUNT_GATEWAY_*`・`ACCOUNT_SHADOW`）・実口座への切り替え（`AUTO_TRADE_MODE`・`mode == "live"`・ai-company の `stockfixer.live_trading`）・元手
- 口座の秘密とホストに届く道: `.github/`・`auto_deploy.ps1`・`deploy_window.ps1`・`docker-compose*`・`.env*`・`python/sandbox_runner/`

リスクの上限の値（`python/config/settings.py`・`python/config/trading_policy.py`）と採点の錨（`python/src/scoring/`）は Claude Code が変えてよい。マージすると ai-company の runner が人間に知らせる。

---

## Commands

All commands run from the `python/` directory unless noted. Use `py` (not `python`) on Windows.

### Setup
```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt
pre-commit install
pre-commit install --hook-type commit-msg
```

### PR 前の一括チェック（CI と同等）
```powershell
# Windows
cd python; .\check-ci.ps1
```
```bash
# Linux/Mac
cd python && bash check-ci.sh
```
lint / mypy / pylint / import-linter / unit tests (cov≥80%) / bandit / pip-audit を順に実行する。
`bandit` と `pip-audit` は未インストール時はスキップ（`pip install bandit pip-audit` で有効化）。

### Lint & Format（個別実行）
引数の設定は `pyproject.toml` / `.flake8` が正本。コマンドに直接書かないこと。
```bash
cd python/
black .
isort .
flake8 .
mypy src/
pre-commit run --all-files
```

### Tests
```bash
# Unit tests with coverage gate (≥80% required — same as CI)
# The LightGBM/XGBoost real-fit regression test (#615) is run separately,
# serially: under pytest-xdist its native-extension internals contend across
# workers and go flaky on CPU-constrained runners, even at -n 2 or n_jobs=1.
python -m pytest tests/unit/ -n 2 -v \
  --ignore=tests/unit/test_predict_unified_lightgbm_alignment.py \
  --cov=src --cov-branch --cov-report= --cov-fail-under=0
python -m pytest tests/unit/test_predict_unified_lightgbm_alignment.py -v \
  --cov=src --cov-branch --cov-append --cov-report=term-missing --cov-fail-under=80

# Integration tests (real DB/API, takes minutes)
python -m pytest tests/integration/ -v

# E2E tests (excluding slow)
python -m pytest tests/e2e/ -v -m "not slow"

# Single test
python -m pytest tests/unit/path/to/test_file.py::ClassName::test_method -v
```

### Run Entry Points
```bash
python run_data_creation.py --market us --symbol AAPL     # fetch + feature engineering
python run_model_creation.py --market us --symbol AAPL    # train per-symbol model
python run_unified_model_training.py                       # train all-symbols ensemble
python run_predict.py --mode single|watchlist|top10        # generate predictions
python run_backtest.py --market us --symbol AAPL --start 2024-01-01 --end 2025-01-01
python run_backtest_optimize.py --market us --symbol AAPL  # grid search optimization
python run_discord_bot.py
python run_scheduler.py --with-bot
python run_scheduler.py --run-now daily|weekly|optimization
```

### Docker
```bash
docker build -t stockfixer:dev ./python
docker-compose up -d
docker-compose logs -f stockfixer
```

---

## Architecture

### Layered Architecture (strict top→down dependencies only)

```
run_*.py          CLI entry points — argument parsing only, NO business logic
    ↓
api/              HTTP health endpoints
orchestration/    APScheduler wiring — calls into bounded contexts
    ↓
backtest/  prediction/  trading/  reporting/  watchlist/  market_data/
screening/ rule_engine/
          Bounded contexts — each owns its own types.py and pipelines
    ↓
domain/           Shared kernel — 共有型 (SymbolTask 等) + ports (NotificationPort 等) + ルールの表・暦・純粋なルール関数
infrastructure/   Adapters — domain ports の実装 (yfinance / Discord / in-memory / persistence)
utils/            道具だけ（DB, logging, retry, path, 外部 API の薄いクライアント）
```

### Bounded Contexts (`src/<context>/`)

各 BC は `src/` 直下に配置され、それぞれ `types.py` を持つ:

| Context | 実パス | Responsibility |
|---|---|---|
| `backtest/` | `src/backtest/` | Backtesting pipelines |
| `prediction/` | `src/prediction/` | Forecast pipelines + ranking + model training |
| `trading/` | `src/trading/` | Order execution |
| `reporting/` | `src/reporting/` | Discord notifications |
| `watchlist/` | `src/watchlist/` | Symbol CRUD |
| `market_data/` | `src/market_data/` | yfinance data loading + feature engineering (macro/sentiment 特徴量含む) |
| `screening/` | `src/screening/` | 長期投資スクリーニング (trend/quality/hold) |
| `rule_engine/` | `src/rule_engine/` | ルールベースシグナル生成 |
| `quality/` | `src/quality/` | Claude 駆動の品質系開発自動化 (テスト穴埋め等) |
| `orchestration/` | `src/orchestration/` | Scheduler wiring (APScheduler) |

### Shared Kernel (`src/domain/` + `src/infrastructure/`)

ヘキサゴナルアーキテクチャの中核。BC ではないが全 BC から参照される:

- `domain/types.py` — BC 横断の共有型 (`SymbolTask`, `PredictionResult`, `BatchResult` 等)
- `domain/ports.py` — ポート定義 (`NotificationPort`, `MarketDataPort` 等)
- `domain/trading_rules.py` — 取引ルール定数
- `domain/regime_weights.py` — レジーム別のセクターの重みの表
- `domain/jp_market_holidays.py` — 東証の休場日の表と営業日の判定
- `domain/sector_cap.py` — セクターごとの保有の上限で候補を絞るルール関数
- `domain/signal_rules.py` — 売買シグナルの判断の純粋関数（`backtest/signal_generator.py` の `SignalGenerator` が値を渡して呼ぶ）
- `infrastructure/` — ポートの実装アダプタ (yfinance / Discord / log / in-memory / `infrastructure/persistence/`: domain のリポジトリ／sink ポートを実装する Postgres アダプタ、1 テーブル 1 モジュール)

### Key Data Types (defined in each BC's `types.py`)

- `SymbolTask` — batch execution unit (market, symbol, horizon)
- `FeatureLoadResult` — feature loading outcome
- `TrainingMetrics` — model stats (RMSE, accuracy, sample count)
- `PredictionResult` — single stock prediction (price, change rate, timestamp)

### Broker Abstraction

`src/trading/brokers/base.py` defines `BrokerBase`. Two implementations:
- `trading/brokers/paper/` — PostgreSQL-backed paper trading (default; `paper_orders` / `paper_positions` / `paper_balance`)
- `trading/brokers/kabu/` — Kabu Station API for real trades

Brokers are injected into services; never referenced concretely from above layers.

### Pipelines

各 BC 配下に配置:
- `market_data/pipeline.py` — fetch → technical analysis → PostgreSQL (`market_data_raw`, `stock_features`)
- `prediction/training_pipeline/` — train per-symbol XGBoost/LightGBM
- `prediction/unified_model_pipeline.py` — train ensemble across all symbols
- `prediction/prediction_pipeline.py` — predict + rank top10/worst10
- `backtest/pipeline/` — backtesting execution
- `orchestration/scheduler.py` — wires APScheduler daily/weekly jobs

### Storage

- **PostgreSQL** (psycopg3 + connection pool, `src/utils/db/_connection.py`): URL from `DATABASE_URL` (`get_database_url()`; unset → the test-only DB on 127.0.0.1:5433). Tables are created by `run_migrations()` from `src/utils/db/migrations/NNNN_*_postgres.sql`; see `docs/DATABASE_SCHEMA.md`
  - `stock_features` — (market, symbol, row_num) → OHLCV + indicators + lags
  - `prediction_results` — (market, symbol, predicted_at, model_version) → predictions
- **Models**: `python/models/` — joblib files per symbol
- **Logs**: `Logs/` — rotating INFO + ERROR logs
- **Results**: `python/results/` — backtest CSVs, `optimal_params.json`

### Research (`research/`)

本番と切り離した研究の台（`sfr` パッケージ）。本番のコードは import しない。予想や戦略の新しい案は、本番を変える前にここで測る。holdout（2026-06-01 以後）は1回だけ使い `research/holdout_log.md` に残す。詳しくは `research/README.md`。

---

## Git Workflow

**メインブランチ**: `develop`（PR のベースブランチはすべて `develop`）

### 作業開始前（スキップ禁止）
```bash
git fetch
git status          # または git branch -vv
git pull            # ベースブランチが古い場合
```

### コミットメッセージ規約（Conventional Commits）
```
<type>: <subject>   # type: feat/fix/docs/refactor/test/chore
```
例: `feat: 統合モデル予測機能を追加`

### ブランチ命名
- `feature/機能名`, `fix/内容`, `refactor/対象`, `docs/対象`

### PR ボディ必須セクション（CI の `validate-pr-body` がチェック）

```markdown
## version_impact
minor          # major / minor / patch / none のいずれか1語

## version_rationale
（変更根拠を1文以上）

## VERSION 更新
- version_update_required: yes   # major/minor/patch → yes, none → no
- version_before: X.Y.Z
- version_after: X.Y.Z

## VERSION 未更新理由
（version_update_required: yes の場合は「該当なし」でも見出しは必須）
```

バージョン判定の正本: `docs/VERSIONING_POLICY.md`

### requirements*.txt 変更時（PR 前に必須）
```bash
pip install pip-audit
pip-audit -r requirements.txt
pip-audit -r requirements-dev.txt
```

---

## Key Rules

- **`run_*.py` files** are CLI wrappers only: parse args, call service layer, print results. No business logic, data transforms, or direct DB access.
- **Strict layering**: upper layers import lower ones, never the reverse. BC modules (`backtest/`, `prediction/` 等) do not import from `orchestration/` or `api/`.
- **utils/ に業務の処理を置かない**: 売買の判断・表・暦は domain/、1つの BC しか使わない処理はその BC へ。utils/ に新しいモジュールを足すときは tests/unit/test_utils_allowlist.py に理由を書く。
- **Types over dicts**: use dataclass types from each BC's `types.py`, not raw dicts.
- **Logging**: all modules use `get_logger(__name__)` from the unified factory in `utils/`. Never use bare `except: pass` — always `logger.error("...", exc_info=True)`.
- **Time**: UTC internally, display as `Asia/Tokyo`.
- **Keep batch DB writes sequential**: PostgreSQL itself accepts concurrent writers, but batch writes stay on one thread, as `write_batch_to_db()` in `market_data/batch_db_write.py` does. `upsert_stock_features()` may run `ALTER TABLE stock_features ADD COLUMN` inside its DELETE→INSERT transaction, so parallel writers block or deadlock on the table lock, and the pool gives each process at most 4 connections (`max_size=4`; waiting over 30 s raises `DbLockTimeoutError`). Connections autocommit each statement; wrap multi-statement writes in `con.transaction()`. Use `get_readonly_connection()` for a read-only connection outside the pool.
- **Prohibited files** — never read or modify without explicit user confirmation: `.env`, `src/env/**`, `*/config/secrets.*`, `*.pem`, any file containing API keys or tokens.

---

## Configuration

All constants live in `python/config/settings.py` with environment variable overrides via `.env`:

| Variable | Default |
|---|---|
| `DISCORD_BOT_TOKEN` | — |
| `DISCORD_WEBHOOK_URL` | — |
| `LOG_LEVEL` | INFO |
| `MAX_DAILY_LOSS_RATE` | 2% |
| `MAX_POSITION_RATE` | 10% |
| `MAX_POSITIONS` | 10 |
| `BUY_THRESHOLD` | +0.5% |
| `SELL_THRESHOLD` | -0.5% |
| `PAPER_INITIAL_BALANCE` | ¥1,000,000 |
