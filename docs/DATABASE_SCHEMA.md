# PostgreSQL テーブル定義

StockFixer が使用する PostgreSQL データベースのテーブル定義を記載する。
接続先は環境変数 `DATABASE_URL`（`src/utils/data_path_utils.py` の `get_database_url()`）で決まる。
本番は compose の `stockfixer` サービスが設定し、未設定のときはテスト専用の DB（127.0.0.1:5433）を指す。

テーブルは `src/utils/db/migration_runner.py` の `run_migrations()` が作る。
`src/utils/db/migrations/` の `NNNN_<説明>_postgres.sql` を番号の順に流し、適用済みの番号を `schema_migrations` に記録する。
`src/utils/db/_connection.py` の `_db_connection()` が、プロセスで最初に接続したときに advisory lock（`pg_advisory_lock`）を取って1回だけ呼ぶ。
列の正本は migration の SQL であり、この文書と食い違うときは SQL を正とする。

---

## テーブル一覧

### migration が作るテーブル

| テーブル名 | 用途 | 主キー | 定義 |
|-----------|------|--------|------|
| `stock_features` | 特徴量データ（テクニカル指標＋ラグ特徴量＋ターゲット） | `(market, symbol, row_num)` | 0001 |
| `prediction_results` | 予測結果 | `(market, symbol, predicted_at, model_version)` | 0001 |
| `market_data_raw` | 生OHLCVデータ | `(market, symbol, timeframe, ts)` | 0001 |
| `index_membership_history` | 指数の構成銘柄の履歴 | `(market, symbol, snapshot_date)` | 0001 |
| `model_metrics` | モデルの学習の指標 | `(market, symbol, model_name, trained_at)` | 0001 |
| `prediction_accuracy` | 予測と実績の突き合わせ | `(market, symbol, model_name, predicted_at, horizon)` | 0001 |
| `paper_balance` | 紙の売買の現金残高（1行） | なし | 0001 |
| `paper_cash_events` | 紙の売買の現金の入出の記録 | `id` | 0010 |
| `paper_orders` | 紙の売買の注文 | `order_id` | 0001・0002・0014 |
| `paper_positions` | 紙の売買の買いの保有 | `symbol` | 0001 |
| `paper_short_positions` | 紙の売買の空売りの保有 | `symbol` | 0001 |
| `paper_real_diff` | 紙と実口座の約定の差 | `(market, symbol, predicted_at, side)` | 0001 |
| `order_run_summary` | 発注の回ごとの集計 | `run_id` | 0001 |
| `dd_state` | ドローダウンの基準（Broker ごとに1行。`broker_name` に一意の索引） | `id` | 0001・0008 |
| `shap_values` | SHAP 値 | `(market, symbol, model_name, trained_at, feature)` | 0001 |
| `feature_selection_log` | 特徴量の選択の記録 | `(market, symbol, model_name, trained_at, feature)` | 0001 |
| `experiment_runs` | 実験トラッキング（モデル学習・WF実行の記録） | `run_id` | 0001 |
| `data_quality_log` | データの品質の検査の記録 | なし | 0001 |
| `system_config` | キーと値の設定 | `key` | 0001 |
| `accuracy_weekly_snapshots` | 予測の精度の週ごとの記録 | `(week_start, market, symbol)` | 0001・0003 |
| `earnings_calendar` | 決算日 | `(market, symbol, event_date)` | 0001 |
| `stock_fundamentals` | 財務の値 | `(market, symbol)` | 0001・0004 |
| `strategy_promotions` | 戦略ファクトリーの昇格の記録 | `pr_number` | 0001 |
| `factory_runs` | 戦略ファクトリーの評価の結果 | `hypothesis_hash` | 0001 |
| `claude_reasoning` | Claude の推論のログ | `run_id` | 0001 |
| `rule_best_by_symbol` | 銘柄ごとの最優秀ルール | `(market, symbol)` | 0001・0009 |
| `rule_daily_signals` | ルールの日次シグナル | `(signal_date, market, symbol)` | 0001 |
| `allocation_rebalance_log` | 配分のリバランスの記録 | `id` | 0005 |
| `regime_leverage_log` | レジームのレバレッジの記録 | `id` | 0006 |
| `symbol_master` | 銘柄名・セクター | `(market, symbol)` | 0007 |
| `morning_view_log` | 朝の見通しと判定 | `day` | 0012 |
| `schema_migrations` | 適用済みの migration の番号 | `version` | `migration_runner.py` の `_ensure_schema_migrations()` |

### migration の外で作るテーブル

採点の表は `src/scoring/db.py` の `ensure_scoring_tables()` が `CREATE TABLE IF NOT EXISTS` で作る。
migration の 0011・0013 は、この表が無い DB でも流れるよう `ALTER TABLE IF EXISTS` で列を足す。

| テーブル名 | 用途 | 定義 |
|-----------|------|------|
| `rule_signal_outcomes` | ルールのシグナルの採点の結果 | `src/scoring/db.py`（0013 で `signed_excess_return` を追加） |
| `rule_signal_versions` | シグナルを出した版の記録 | `src/scoring/db.py` |
| `prediction_history` | 予測の履歴の写し | `src/scoring/db.py` |
| `rule_best_history` | 最優秀ルールの履歴 | `src/scoring/db.py`（0011 で `sell_only` を追加） |

`claude_reasoning`・`factory_runs`・`strategy_promotions`・`rule_best_by_symbol`・`rule_daily_signals` は、migration 0001 に加えて各モジュールにも同じ `CREATE TABLE IF NOT EXISTS` が残る（`src/trading/claude_reasoning_log.py`・`src/utils/db/factory_runs.py`・`src/utils/db/strategy_promotions.py`・`src/utils/db/rule_results.py`）。

以下では、予想の流れの中心の4つの表の列を記載する。

---

## stock_features

特徴量生成済みの株価データを格納するテーブル。銘柄ごとに DELETE → INSERT で全行入れ替えする（1つのトランザクションで行い、落ちたら前の行を残す）。

### 固定列（CREATE TABLE で定義）

| 列名 | 型 | NULL | 説明 |
|------|-----|------|------|
| `market` | VARCHAR | NOT NULL | マーケット識別子（`jp`, `us`） |
| `symbol` | VARCHAR | NOT NULL | 銘柄コード（`7203`, `AAPL`） |
| `row_num` | INTEGER | NOT NULL | 行番号（時系列順序の保持用、0始まり） |

**主キー**: `(market, symbol, row_num)`

### 動的列（ALTER TABLE ADD COLUMN で自動追加）

DataFrame の列に応じて `src/utils/db/stock_features.py` の `_ensure_columns()` が `ALTER TABLE ... ADD COLUMN IF NOT EXISTS` で列を追加する（migration に一本化する原則の例外）。型はpandas dtypeから推定される。

| pandas dtype | → SQL型 |
|-------------|---------|
| int系 | BIGINT |
| float系 | DOUBLE PRECISION |
| bool | BOOLEAN |
| datetime64 | TIMESTAMP |
| その他 | VARCHAR |

#### 代表的な動的列

| 列名 | 型 | 説明 |
|------|-----|------|
| `Open` | DOUBLE | 始値 |
| `High` | DOUBLE | 高値 |
| `Low` | DOUBLE | 安値 |
| `Close` | DOUBLE | 終値 |
| `Volume` | BIGINT | 出来高 |
| `SMA_5` | DOUBLE | 5日単純移動平均 |
| `SMA_20` | DOUBLE | 20日単純移動平均 |
| `SMA_60` | DOUBLE | 60日単純移動平均 |
| `RSI_14` | DOUBLE | 14日RSI |
| `MACD` | DOUBLE | MACD |
| `MACD_signal` | DOUBLE | MACDシグナル |
| `BB_upper` | DOUBLE | ボリンジャーバンド上限 |
| `BB_lower` | DOUBLE | ボリンジャーバンド下限 |
| `Close_lag1` 〜 `Close_lag5` | DOUBLE | 終値のラグ特徴量 |
| `Volume_lag1` 〜 `Volume_lag5` | DOUBLE | 出来高のラグ特徴量 |
| `y` | DOUBLE | ターゲット変数（翌営業日終値） |
| `market_encoded` | BIGINT | マーケットの数値エンコード（us=0, jp=1） |

> **注意**: 実際の列は特徴量生成パイプラインの実装に依存し、上記は代表例（型は DOUBLE PRECISION などの PostgreSQL の型になる）。
> 列の完全な一覧は `information_schema.columns`（`table_name = 'stock_features'`）で確認できる。

### CRUD操作

| 操作 | 関数 | 説明 |
|------|------|------|
| INSERT | `upsert_stock_features(market, symbol, df)` | DELETE → INSERT（銘柄単位で全行入替） |
| SELECT（1銘柄） | `load_stock_features(market, symbol)` | 管理列(market, symbol, row_num)を除外して返却 |
| SELECT（全銘柄） | `load_all_stock_features()` | market, symbol列付き（統合モデル学習用） |
| DELETE | `delete_stock_features(market, symbol)` | 銘柄単位で削除 |
| 銘柄一覧 | `get_all_symbols()` | `(market, symbol)` タプルのリスト |

---

## prediction_results

予測結果を格納するテーブル。予測実行のたびに対象銘柄の既存データを DELETE してから INSERT する（1つのトランザクション）。
関数は `src/prediction/db/prediction_results.py` にある。

### 列定義

| 列名 | 型 | NULL | 説明 |
|------|-----|------|------|
| `market` | VARCHAR | NOT NULL | マーケット識別子（`jp`, `us`） |
| `symbol` | VARCHAR | NOT NULL | 銘柄コード（`7203`, `AAPL`） |
| `predicted_at` | VARCHAR | NOT NULL | 予測実行日時（`YYYYMMDD_HHMMSS` 形式） |
| `model_version` | VARCHAR | NOT NULL（既定 `'production'`） | 予測したモデルの区分（本番と challenger を分ける） |
| `run_id` | VARCHAR | NULL可 | 予測の回の ID |
| `current_price` | DOUBLE PRECISION | NULL可 | 現在値（直近終値） |
| `avg_pred_price` | DOUBLE PRECISION | NULL可 | 予想終値（複数モデルの平均） |
| `diff_ratio` | DOUBLE PRECISION | NULL可 | 予想変化率 `(avg_pred_price - current_price) / current_price` |
| `model_count` | INTEGER | NULL可 | 予測に使用したモデル数 |
| `confidence_ratio` | DOUBLE PRECISION | NULL可 | モデル間のばらつきから出す確信度 `1 / (1 + model_std)`（`src/prediction/predict_single.py`） |
| `avg_pred_price_3d` | DOUBLE PRECISION | NULL可 | 3日後予想終値（多ホライズン時） |
| `avg_pred_price_5d` | DOUBLE PRECISION | NULL可 | 5日後予想終値 |
| `avg_pred_price_10d` | DOUBLE PRECISION | NULL可 | 10日後予想終値 |
| `diff_ratio_3d` | DOUBLE PRECISION | NULL可 | 3日後予想変化率 |
| `diff_ratio_5d` | DOUBLE PRECISION | NULL可 | 5日後予想変化率 |
| `diff_ratio_10d` | DOUBLE PRECISION | NULL可 | 10日後予想変化率 |
| `confluence_score` | INTEGER | NULL可 | 1d予測と同方向のホライズン数（多ホライズン時） |

**主キー**: `(market, symbol, predicted_at, model_version)`

### CRUD操作

| 操作 | 関数 | 説明 |
|------|------|------|
| INSERT | `save_prediction_results(predicted_at, results: list[PredictionResult])` | 対象銘柄の既存データを DELETE → INSERT |
| SELECT | `load_prediction_results(predicted_at, market, top_n, worst_n)` | predicted_at=None で最新、top_n/worst_n でフィルタ |
| 最新タイムスタンプ | `load_latest_prediction_timestamp()` | 最新の predicted_at を返す |
| マーケット一覧 | `load_prediction_markets(predicted_at)` | 指定タイムスタンプのマーケット一覧 |

---

## market_data_raw

yfinance から取得した生の OHLCV データを格納するテーブル。`src/utils/db/market_data.py` の `upsert_raw_ohlcv()` が `bulk_upsert()`（`src/utils/db/_bulk.py`）で主キーごとに上書きし、べき等に保存する。

### 列定義

| 列名 | 型 | NULL | デフォルト | 説明 |
|------|-----|------|-----------|------|
| `market` | VARCHAR | NOT NULL | — | マーケット識別子（`jp`, `us`） |
| `symbol` | VARCHAR | NOT NULL | — | 銘柄コード（`7203`, `AAPL`） |
| `ticker` | VARCHAR | NOT NULL | — | yfinance向けティッカー（`7203.T`, `AAPL`） |
| `timeframe` | VARCHAR | NOT NULL | — | 時間軸（`1d` 等） |
| `ts` | TIMESTAMP | NOT NULL | — | タイムスタンプ（日足の場合は日付） |
| `open` | DOUBLE PRECISION | NULL可 | — | 始値 |
| `high` | DOUBLE PRECISION | NULL可 | — | 高値 |
| `low` | DOUBLE PRECISION | NULL可 | — | 安値 |
| `close` | DOUBLE PRECISION | NULL可 | — | 終値 |
| `volume` | BIGINT | NULL可 | — | 出来高 |
| `adj_close` | DOUBLE PRECISION | NULL可 | — | 調整後終値 |
| `source` | VARCHAR | NOT NULL | `'yfinance'` | データソース |
| `ingested_at` | TIMESTAMP | NOT NULL | `CURRENT_TIMESTAMP` | データ取り込み日時 |

**主キー**: `(market, symbol, timeframe, ts)`

### CRUD操作

| 操作 | 関数 | 説明 |
|------|------|------|
| UPSERT | `upsert_raw_ohlcv(rows: list[dict])` | 主キーで上書き（べき等）。保存行数を返却 |
| SELECT | `load_raw_ohlcv(market, symbol, start_date, end_date, timeframe)` | インデックス=Date、列名はyfinance形式（先頭大文字） |

### 読み出し時の列名変換

`load_raw_ohlcv()` は読み出し時にカラム名を yfinance 形式に変換する。

| DB列名 | → 返却時の列名 |
|--------|---------------|
| `open` | `Open` |
| `high` | `High` |
| `low` | `Low` |
| `close` | `Close` |
| `volume` | `Volume` |
| `adj_close` | `Adj Close` |

---

## experiment_runs

モデル学習・Walk-Forward 実行ごとに実験メタデータを記録するテーブル（R-211 実験トラッキング基盤）。  
R-206（Optuna ハイパーパラメータ最適化）・R-207（A/B テスト）のインフラ共有テーブルとして機能する。  
`src/utils/db/experiment.py` の `save_experiment_run()` が `INSERT ... ON CONFLICT (run_id) DO UPDATE` で書くため、同一 `run_id` の再実行時は上書きされる。

### 列定義

| 列名 | 型 | NULL | デフォルト | 説明 |
|------|-----|------|-----------|------|
| `run_id` | VARCHAR | NOT NULL | — | 一意の実験ID（UUID v4）。`generate_run_id()` で生成 |
| `market` | VARCHAR | NOT NULL | — | マーケット識別子（`jp`, `us`） |
| `symbol` | VARCHAR | NOT NULL | — | 銘柄コード（`7203`, `AAPL`） |
| `model_name` | VARCHAR | NOT NULL | — | モデル名（`StockXGBoostModel`, `StockLightGBMModel` 等） |
| `trained_at` | VARCHAR | NOT NULL | — | 学習日時文字列（`YYYYMMDD_HHMMSS` 形式） |
| `horizon` | INTEGER | NOT NULL | `1` | 予測ホライズン（営業日） |
| `rmse` | DOUBLE PRECISION | NULL可 | — | 学習データでの RMSE |
| `directional_accuracy` | DOUBLE PRECISION | NULL可 | — | 方向正解率（0.0〜1.0）。WF実行時は `win_rate` を格納 |
| `n_samples` | INTEGER | NULL可 | — | 学習サンプル数 |
| `n_features` | INTEGER | NULL可 | — | 使用特徴量数 |
| `feature_hash` | VARCHAR | NULL可 | — | 特徴量セットのハッシュ（SHA-256 先頭16文字）。特徴量来歴トラッキング用 |
| `params_json` | VARCHAR | NULL可 | — | モデルハイパーパラメータ等を JSON 文字列で格納 |
| `created_at` | TIMESTAMP | NOT NULL | `CURRENT_TIMESTAMP` | レコード作成日時 |

**主キー**: `(run_id)`

### CRUD操作

| 操作 | 関数 | 説明 |
|------|------|------|
| INSERT | `save_experiment_run(run_id, market, symbol, model_name, trained_at, ...)` | `ON CONFLICT (run_id) DO UPDATE`（べき等） |
| SELECT | `load_experiment_runs(market, symbol, model_name, limit)` | created_at 降順。フィルタは全て省略可 |
| 最良ラン取得 | `load_best_run(market, symbol, model_name, metric)` | `directional_accuracy`（大きい順）または `rmse`（小さい順）で1件取得 |
| ID生成 | `generate_run_id()` | UUID v4 文字列を返す |

---

## テーブル間の関係

```
stock_features                    prediction_results
┌──────────────────────┐          ┌──────────────────────────┐
│ market   (PK)        │          │ market        (PK)       │
│ symbol   (PK)        │          │ symbol        (PK)       │
│ row_num  (PK)        │          │ predicted_at  (PK)       │
│ ...特徴量列(動的)...  │          │ current_price            │
│ y (ターゲット)        │          │ avg_pred_price           │
└──────────────────────┘          │ diff_ratio               │
        │                         │ model_count              │
        │ 学習データ               └──────────────────────────┘
        │                                    ▲
        ▼                                    │ 予測結果保存
  ┌──────────┐                               │
  │  モデル   │ ── 予測 ──────────────────────┘
  │ (.joblib) │
  └──────────┘
        ▲
        │ OHLCV → 特徴量生成
        │
market_data_raw
┌──────────────────────────┐
│ market     (PK)          │
│ symbol     (PK)          │
│ timeframe  (PK)          │
│ ts         (PK)          │
│ ticker                   │
│ open, high, low, close   │
│ volume, adj_close        │
│ source, ingested_at      │
└──────────────────────────┘
```

### データフロー

1. **市場データ取得**: yfinance → `market_data_raw`（生OHLCV保存）
2. **特徴量生成**: `market_data_raw` の OHLCV → テクニカル指標・ラグ特徴量算出 → `stock_features`
3. **モデル学習**: `stock_features` → XGBoost/LightGBM 学習 → `.joblib` 保存
4. **予測実行**: `stock_features`（最新行）+ `.joblib` → 予測 → `prediction_results`

---

## 接続管理

接続は `src/utils/db/_connection.py` が psycopg3 で管理する。

| 関数 | 用途 | 接続モード | ライフサイクル |
|------|------|-----------|---------------|
| `_db_connection()`（公開別名 `db_connection`） | 通常の読み書き | 読み書き可・autocommit | プロセスごとのコネクションプールから借りて返す。初回に `run_migrations()` を流す |
| `get_readonly_connection()` | 読み取り専用の単発接続 | 読み取り専用・autocommit | プールを介さない。呼出側で `close()` 必要 |
| `close_connection()` | 状態リセット | — | プールを閉じ、テーブル初期化の印を戻す |
| `set_test_connection()` | テスト専用 | — | 以降の `_db_connection()` を1つの共有接続に固定する |

### 接続設定

```python
ConnectionPool(get_database_url(), min_size=1, max_size=4, kwargs={"autocommit": True})
```

| パラメータ | 値 | 説明 |
|-----------|-----|------|
| `min_size` | 1 | プールが持つ最小の接続数 |
| `max_size` | 4 | プロセスあたりの最大の接続数 |
| `autocommit` | True | 各文が独立に確定する。複数の文をまとめるときは `con.transaction()` を使う |
| 借りるときの待ち | 30秒 | 空きが無いまま過ぎると `DbLockTimeoutError` |

---

*Last updated: 2026-12-22*
