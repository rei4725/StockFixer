# デプロイ Runbook

## 重要制約: 単一プロセス制約（DB への書き込みは直列）

本番の DB は PostgreSQL（compose のサービス `postgres`、コンテナ名 `stockfixer-postgres`、DB 名・利用者名とも `stockfixer`）である。
**PostgreSQL 自体は複数の書き手を受け付けるが、バッチの書き込みは直列に1本ずつ行う。** 理由は次の2つ。

- `upsert_stock_features()` は、DELETE→INSERT のトランザクションの中で `ALTER TABLE stock_features ADD COLUMN` を流すことがある。書き手が並ぶと、表のロックで待ち合うかデッドロックする
- 接続のプールは1プロセスにつき最大4本（`max_size=4`）で、空きを30秒待っても取れないと `DbLockTimeoutError` になる

### NG パターン（絶対禁止）
- `docker exec` で書き込みを伴う run_*.py を同時に複数起動する
- スケジューラーのバッチが走っている間に、書き込みを伴う run_*.py を重ねて起動する
- 本番の DB に書くつもりで、ホストの Python から run_*.py を直接実行する（`DATABASE_URL` が未設定だと、本番ではなくテスト専用の `postgres-test`（127.0.0.1:5433）につながる）

### OK パターン
- `docker exec stockfixer python run_*.py`（直列1本ずつ）
- 読み取りだけの処理は並行して実行できる

### DB の使用状況の確認
ロックはファイルではなく PostgreSQL の中にある。`pg_isready` と `pg_stat_activity` で見る（「5-2. 原因の特定」）。

---

## 1. 正常デプロイ手順

週次自動再デプロイ（`weekly_redeploy.ps1`）が毎週月曜 02:00 に自動実行されるが、以下は手動で同等の操作を行う手順。

### 1-1. 前提確認

```powershell
# 作業ディレクトリ
cd C:\src\StockFixer

# コンテナ状態確認
docker ps --filter name=stockfixer

# 現在の VERSION 確認
Get-Content VERSION
```

### 1-2. git タグ付け & プッシュ

```powershell
# 最新コードを取得
git pull origin develop

# バージョンを更新（例: 1.14.0 → 1.15.0）
# VERSION ファイルを編集後
git add VERSION
git commit -m "chore: バージョンを 1.15.0 に更新"
git tag v1.15.0
git push origin develop --tags
```

### 1-3. ビルド用環境変数セット

```powershell
$env:VERSION    = (Get-Content VERSION).Trim()
$env:BUILD_DATE = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
$env:GIT_COMMIT = git rev-parse --short HEAD

Write-Host "VERSION=$($env:VERSION)  GIT_COMMIT=$($env:GIT_COMMIT)"
```

### 1-4. Docker イメージビルド & コンテナ再起動

```powershell
docker compose up -d --build
```

### 1-5. 起動確認

```powershell
# コンテナが Up になるまで待機（5秒後に確認）
Start-Sleep -Seconds 5
docker ps --filter name=stockfixer --format "{{.Status}}"

# 起動ログ確認
docker compose logs --tail 30
```

### 1-6. weekly_redeploy.ps1 を手動実行する場合

```powershell
# スクリプトはプロジェクトルートに配置されている
.\weekly_redeploy.ps1

# 実行ログ確認
Get-Content Logs\redeploy.log -Tail 50
```

`weekly_redeploy.ps1` は以下を自動で実行する:
1. `git pull origin develop`
2. pip パッケージ同期
3. Smoke Test / Unit Test / E2E Test（失敗時はデプロイ中断）
4. `VERSION` / `BUILD_DATE` / `GIT_COMMIT` を環境変数にセット
5. `docker compose up -d --build`
6. コンテナ起動確認 → `Logs/redeploy.log` に記録

---

## 2. ロールバック手順

デプロイ後に問題が発生した場合、前バージョンのイメージに戻す。

### 2-1. 問題の確認

```powershell
# エラーログ確認
docker compose logs --tail 100
Get-Content Logs\stockfixer_error.log -Tail 50
```

### 2-2. 現在のコンテナ停止

```powershell
docker compose stop
```

### 2-3. ロールバック先バージョンの確認

```powershell
# ローカルに保存されているイメージ一覧
docker images stockfixer

# git タグ一覧
git tag --sort=-version:refname | Select-Object -First 10
```

### 2-4. 前バージョンのコードに戻す

```powershell
# 前バージョンのタグ（例: v1.14.0）をチェックアウト
git checkout v1.14.0

# 前バージョンでイメージを再ビルド
$env:VERSION    = "1.14.0"
$env:BUILD_DATE = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
$env:GIT_COMMIT = git rev-parse --short HEAD

docker compose up -d --build
```

### 2-5. バージョン切り戻し後の確認

```powershell
# コンテナ稼働確認
docker ps --filter name=stockfixer

# イメージのバージョンラベル確認
docker inspect stockfixer --format '{{index .Config.Labels "org.opencontainers.image.version"}}'

# 日次パイプラインの疎通テスト
docker exec stockfixer python run_predict.py --mode single --market us --symbol AAPL
```

### 2-6. 正常バージョンに戻す

ロールバック後、develop ブランチの修正が完了したら以下で正常状態に戻す:

```powershell
git checkout develop
git pull origin develop
# → 「1. 正常デプロイ手順」を再実行
```

---

## 3. 手動デプロイ手順（Docker 直接操作）

スケジューラーや `weekly_redeploy.ps1` を使わず、手動で Docker を操作する場合。

### 3-1. コンテナ起動・停止

```powershell
# バックグラウンド起動
docker compose up -d

# 停止（データは volumes で保持）
docker compose stop

# 再開
docker compose start

# 再起動
docker compose restart

# 完全削除（データは volumes で残る）
docker compose down
```

> **注意**: Docker Desktop の GUI「Run」ボタンは使用しない。`env_file` 設定が適用されず `.env` の環境変数（`DISCORD_BOT_TOKEN` 等）がコンテナに渡らない。

### 3-2. イメージビルドのみ

```powershell
# 通常ビルド
docker compose build

# キャッシュなし完全再ビルド（依存ライブラリを丸ごと再インストールする場合）
docker compose build --no-cache
```

### 3-3. コンテナ内でのスクリプト手動実行

コンテナが起動中の場合は `docker exec` で直列に実行する（並列起動禁止）。

```powershell
# データ取得（全銘柄）
docker exec stockfixer python run_data_creation.py --batch

# 単一銘柄
docker exec stockfixer python run_data_creation.py --market jp --symbol 7203

# 統合モデル学習
docker exec stockfixer python run_unified_model_training.py

# 予測実行（Top10/Worst10）
docker exec stockfixer python run_predict.py --mode top10

# 日次パイプライン即時実行
docker exec stockfixer python run_scheduler.py --run-now daily

# 週次パイプライン即時実行
docker exec stockfixer python run_scheduler.py --run-now weekly
```

### 3-4. ログ確認

```powershell
# リアルタイムログ
docker compose logs -f

# 末尾100行
docker compose logs --tail 100

# エラーのみ
Get-Content Logs\stockfixer_error.log -Tail 100
```

---

## 4. バックアップのリストア手順（NF-602）

PostgreSQL のデータおよび学習済みモデル（`python/models/`）のリストア手順。

バックアップは `python/src/orchestration/backup_pipeline.py` が毎日 `pg_dump -Fc` で取り、`python/data/backups/<YYYYMMDD_HHMMSS>/stockfixer.dump` に最大5世代残す（コンテナの中では `/app/data/backups/`）。フォルダ名の時刻はコンテナの時計で、UTC である。

> **注意（戻す前に必ず読む）**
> - 4-2 の手順5は、**今の表を消して dump の中身に置き換える**
> - **dump を取った時刻より後の約定・残高・評価額・予測は戻らない**
> - `python/results/` のファイル（スケジューラーの状態、週の成績など）は dump に入っておらず、今のまま残る。DB とは時点がずれる
> - dump を最初から最後まで戻す通しの復元は、まだ誰も試していない。確かめてあるのは `pg_restore --list` で読めることまでである
> - `pg_restore` は必ず `stockfixer` コンテナのものを使う。`postgres` コンテナの v16 の `pg_restore` では、v17 の `pg_dump` が作った dump を読めない。詳しくは [postgres_cutover.md](runbooks/postgres_cutover.md) の「pg_dumpバックアップの復元手順」

### 4-1. dump を選び、読めるか確かめる

```powershell
cd C:\src\StockFixer

# 今動いているイメージの版に合わせる（未設定だと compose run が stockfixer:dev を使う）
$env:VERSION = ((docker inspect stockfixer --format '{{.Config.Image}}') -split ':')[-1]

# dump の一覧。大きさが前後の世代とかけ離れていないかも見る
Get-ChildItem python\data\backups -Recurse -Filter stockfixer.dump | Select-Object FullName, Length, LastWriteTime

# 戻す世代のフォルダ名を入れる（以降の手順で使う）
$gen = "<YYYYMMDD_HHMMSS>"

# 目次が読めるか
docker compose run --rm --no-deps stockfixer pg_restore --list "/app/data/backups/$gen/stockfixer.dump"

# 中身を最後まで読めるか（DB には触らない）。終了コード 0 を確認する
docker compose run --rm --no-deps stockfixer pg_restore -f /dev/null "/app/data/backups/$gen/stockfixer.dump"
$LASTEXITCODE
```

目次に `paper_orders`・`paper_balance`・`paper_positions`・`regime_leverage_log` の `TABLE DATA` があることを確認する。

### 4-2. PostgreSQL のリストア

4-1 と同じ PowerShell の窓で続ける（`$env:VERSION` と `$gen` を使う）。

1. **自動デプロイを止める**（10分ごとに動き、develop が進んでいると復元の途中で `stockfixer` を起動する）。管理者の PowerShell で実行する
   ```powershell
   Disable-ScheduledTask -TaskName "StockFixer Auto Deploy"
   ```
   月曜 02:00 の `StockFixer Weekly Redeploy` と重なる時間も避ける。

2. **書き手の `stockfixer` だけを止める**（`docker compose stop` だけだと `postgres` も止まり、復元できない）
   ```powershell
   docker compose stop stockfixer
   docker compose exec postgres pg_isready -U stockfixer -d stockfixer
   ```
   `pg_isready` が `accepting connections` を返さなければ `docker compose up -d postgres` で起動する。それでも起動しないときは、この手順では直せない。`docker compose logs postgres` で原因を調べる。

3. **今の状態の dump を取る**（戻し先を誤ったときの、唯一の戻り道になる）
   ```powershell
   $before = "pre_restore_$(Get-Date -Format 'yyyyMMdd_HHmmss').dump"
   docker compose run --rm --no-deps stockfixer sh -c "pg_dump -Fc -f /app/data/backups/$before -d `$DATABASE_URL"
   $LASTEXITCODE
   Get-Item "python\data\backups\$before"
   ```
   `backups\` の直下のファイルは5世代の整理の対象にならないので、要らなくなったら手で消す。終了コードが 0 でなければ、壊れ方を調べるまで先へ進まない。`run_backup.py` は使わない（世代が1つ増え、いちばん古い dump が消える）。

4. **ほかの接続が残っていないか見る**（残っていると、表を消すところで待たされる）
   ```powershell
   docker compose exec postgres psql -U stockfixer -d stockfixer -c "SELECT pid, application_name, state, xact_start, left(query, 80) AS query FROM pg_stat_activity WHERE datname = 'stockfixer' AND pid <> pg_backend_pid()"
   ```

5. **戻す（今の表が消える）**
   ```powershell
   docker compose run --rm --no-deps stockfixer sh -c "pg_restore --clean --if-exists -d `$DATABASE_URL /app/data/backups/$gen/stockfixer.dump"
   $LASTEXITCODE
   ```
   接続先は、コンテナに設定済みの `DATABASE_URL` をそのまま使う。

   v17 の `pg_restore` は v16 のサーバに無い設定 `transaction_timeout` を送り、`unrecognized configuration parameter "transaction_timeout"` のエラーを1件出して終了コード 1 になる見込みである（この環境では未確認）。**エラーがこの1件だけ**なら、残りは続けて戻っているので 4-4 へ進む。ほかのエラーがあれば、戻しきれていないものとして調べる。`--single-transaction` と `--exit-on-error` は、この1件で復元全体が止まるので付けない。

   途中で失敗すると、一部の表だけが戻った状態になりうる。`stockfixer` は起動せず、原因を直して手順5をやり直すか、手順3の dump（`/app/data/backups/$before`）を同じ命令で戻す。

### 4-3. モデルファイルのリストア

モデルが壊れていなければ、この節は飛ばす。モデルは dump に入っておらず、`python/models/` 全体の写しを取る処理も無い。写しが残るのは、1日先の統合モデルの本番の2つだけである。

| モデル（`python/models/` の下） | 写し | 戻し方 |
|---|---|---|
| `unified/UnifiedStockXGBoost.joblib`・`unified/UnifiedStockLightGBM.joblib` | 夜間の仮の入れ替え・週次の昇格・写しからの戻しが、上書きの前に同じフォルダへ残す。手の学習は残さない | 写しから戻す（下の A）。使える写しが無ければ学び直す（B） |
| `unified/` の `_3d`・`_5d`・`_10d` が付くもの | 無い | 学び直す（B） |
| `unified/` の `_challenger` が付くもの | 無い | 週次の学習で作り直す（C） |
| `<market>_<symbol>/` の銘柄別モデル | 無い | 学び直す（D） |
| `<market>_ExitModel.joblib` | 無い | 学ぶ処理もリポジトリに無く、作り直せない。ファイルが無いか読めなければ、決済は固定のしきい値で判定する |

下の命令は `stockfixer` が動いているときの形である。4-2 から続けていて止めてあるときは、`docker exec stockfixer` を `docker compose run --rm --no-deps stockfixer` に読み替える（4-1 の `$env:VERSION` を使う）。B〜D は DB の特徴量や株価から学ぶので、DB も戻すなら 4-2 を先に終える。この節の命令は、どれも本番では試していない。

**A. 統合モデルを写しから戻す**

写しの名前は `UnifiedStockXGBoost_<YYYYMMDD_HHMMSS>.joblib` と `UnifiedStockLightGBM_<YYYYMMDD_HHMMSS>.joblib` である（同じ秒の写しがもうあれば、末尾に `_2` から番号が付く）。時刻は日本時間で、**その時刻に上書きされる直前の中身**を表す。

1. 写しの一覧を見て、戻す時刻を決める。2つのモデルは組で入れ替わるので、同じ時刻の2つを戻す
   ```powershell
   Get-ChildItem python\models\unified -Filter "UnifiedStock*_20*.joblib" | Sort-Object Name | Select-Object Name, Length, LastWriteTime

   $stamp = "<YYYYMMDD_HHMMSS>"
   ```
   同じ時刻の2つがそろっていなければ、別の時刻を選ぶ。無ければ B へ進む。

2. 写しが読めるか確かめる（ファイルは変えない）。壊れたモデルを上書きしたときの写しは、中身も壊れている
   ```powershell
   docker exec stockfixer python -c "from src.prediction.unified_model_load import load_unified_model as f; [f('UnifiedStock' + k + '_$stamp') for k in ('XGBoost', 'LightGBM')]; print('ok')"
   ```
   `ok` が出なければ、別の時刻を選ぶ。

3. 戻す。予想と発注が動く時間（平日 07:30〜09:00）は避ける
   ```powershell
   docker exec stockfixer python -c "from src.prediction.backtest_promotion import state as s; d = '/app/models/unified/'; lock = s.unified_model_lock(60); lock.acquire(); print(s.restore_backups([d + 'UnifiedStockXGBoost_$stamp.joblib', d + 'UnifiedStockLightGBM_$stamp.joblib'])); s.clear_watch('manual restore')"
   ```
   - 手で `Copy-Item` せず、この関数を使う。2つがそろって戻るか、元のままかのどちらかになり、週次の学習・夜間の入れ替えとも重ならない
   - 60秒待ってもロックが取れなければ `Timeout` で止まり、何も変わらない。学習か入れ替えが動いているので、終わってからやり直す
   - 戻す前の本番のファイル（壊れたもの）も、今の時刻の名前で写される。次に戻すときに選ばない
   - `clear_watch` は、仮の入れ替えの後の見張りが残っていれば消す。戻した後のモデルを、入れ替えた候補として判定させないためである

4. 戻した本番のファイルが読めるか確かめる
   ```powershell
   docker exec stockfixer python -c "from src.prediction.unified_model_load import load_unified_model as f; [f('UnifiedStock' + k) for k in ('XGBoost', 'LightGBM')]; print('ok')"
   ```
   スケジューラーはファイルの更新時刻が変わると読み直すので、再起動は要らない。

**B. 統合モデルを学び直す**

```powershell
# 1日先（本番の2つを、写しを取らずに上書きする）
docker exec stockfixer python run_unified_model_training.py

# 3・5・10日先
docker exec stockfixer python run_unified_model_training.py --horizons 3 5 10

# 学習の確かめの行を見る
Select-String -Path Logs\stockfixer.log -Pattern "統合モデルの学習の確かめ" -Encoding utf8 | Select-Object -Last 8
```

- この学習は A のロックを取らない。日次の道（平日 07:30 から。火曜は週次の学習を含む）、火曜 11:00 の週次の学習、毎晩 22:00 の夜間の入れ替えと重ねない
- 確かめの行の `val_pred_std` が 0.0001 より小さければ、全銘柄にほぼ同じ値を出すモデルである（Discord にも知らせが出る）。本番の名前の学習は途中で打ち切ることがあり、こうなりうる。そのモデルで予想を続けず、[INCIDENT_RESPONSE.md](INCIDENT_RESPONSE.md) の「P2: 予測異常」に従う

**C. challenger を作り直す**

壊れたファイルをどけると、次の火曜の週次の学習が作り直す（本番の入れ替えの直後の週は、もう1週遅れることがある）。ファイルを残すと、更新時刻が今週なら「今週は学習済み」と数えられ、その週は作り直されない。

```powershell
# 壊れているのが LightGBM なら、名前を UnifiedStockLightGBM_challenger に替える
Move-Item python\models\unified\UnifiedStockXGBoost_challenger.joblib python\models\unified\UnifiedStockXGBoost_challenger.joblib.broken
```

**D. 銘柄別モデルを学び直す**

```powershell
# 1銘柄
docker exec stockfixer python run_model_creation.py --market jp --symbol 7203

# ウォッチリストの全銘柄
docker exec stockfixer python run_model_creation.py --batch
```

1銘柄の学習は、失敗や見送りでも終了コードが 0 になる。ログの「のモデル作成が完了しました」で確かめる。

### 4-4. リストア後の疎通確認

`stockfixer` を起動する前に、表の行の数と、いちばん新しい記録の時刻を PostgreSQL で確かめる。

```powershell
# 行の数（0 の表が無いか）
docker compose exec postgres psql -U stockfixer -d stockfixer -c "SELECT 'stock_features' AS t, COUNT(*) FROM stock_features UNION ALL SELECT 'prediction_results', COUNT(*) FROM prediction_results UNION ALL SELECT 'paper_orders', COUNT(*) FROM paper_orders UNION ALL SELECT 'paper_positions', COUNT(*) FROM paper_positions UNION ALL SELECT 'paper_balance', COUNT(*) FROM paper_balance UNION ALL SELECT 'regime_leverage_log', COUNT(*) FROM regime_leverage_log"

# 新しい記録の時刻が、選んだ dump の時刻の直前になっているか
docker compose exec postgres psql -U stockfixer -d stockfixer -c "SELECT (SELECT MAX(created_at) FROM paper_orders) AS last_order, (SELECT MAX(executed_at) FROM regime_leverage_log) AS last_core"
```

`paper_positions` は、保有が無ければ 0 行で正しい。

```powershell
# 止めたコンテナをそのまま起動する
docker compose start stockfixer
docker compose logs --tail 50 stockfixer

# 予測が動作するか確認
docker exec stockfixer python run_predict.py --mode single --market us --symbol AAPL

# 止めた自動デプロイを戻す（管理者の PowerShell）
Enable-ScheduledTask -TaskName "StockFixer Auto Deploy"
```

dump の後に足されたマイグレーションは、起動後の最初の DB 接続で自動で適用される。

### 4-5. ロールバック不可の場合（フルリビルド）

読める dump が1つも無い場合は、DB を空にしてデータを再取得する。

> **注意**: 株価と特徴量は再取得できるが、**紙の口座の注文・残高・評価額と、過去の予測・採点の記録は二度と戻らない**。先に 4-1 の `$env:VERSION` の行と、4-2 の手順1〜3（自動デプロイと `stockfixer` の停止、今の状態の dump）を行う。この手順も通しでは試していない。

```powershell
# DB を作り直す（全データが消える）。接続が残っていると dropdb は失敗する
docker compose exec postgres dropdb -U stockfixer stockfixer
docker compose exec postgres createdb -U stockfixer stockfixer

# 表を作る
docker compose run --rm --no-deps stockfixer python -c "from src.utils.db import init_tables; init_tables()"

# コンテナを起動し、全銘柄のデータを再取得
docker compose start stockfixer
docker exec stockfixer python run_data_creation.py --batch
docker exec stockfixer python run_unified_model_training.py

# 止めた自動デプロイを戻す（管理者の PowerShell）
Enable-ScheduledTask -TaskName "StockFixer Auto Deploy"
```

---

## 5. DB ロック競合時の復旧手順（NF-601）

### 5-1. 症状

- 接続のプール（1プロセス最大4本）から30秒待っても接続を取れない
  ```
  DbLockTimeoutError: PostgreSQLコネクションプールからの接続取得がタイムアウトしました (30.0秒): ...
  ```
  `/health` は同じ待ちを2秒で打ち切り、DB の状態を `busy` と返す。`busy` は使用中を表し、それだけでは異常ではない
- エラーは出ないが、書き込みの処理が進まない（PostgreSQL の中で、ほかの接続の表のロックを待っている）

### 5-2. 原因の特定

```powershell
# PostgreSQL が応答するか。応答しなければ、ロックではなく DB の停止である（この場合も DbLockTimeoutError になりうる）
docker compose exec postgres pg_isready -U stockfixer -d stockfixer

# どの接続が何をしていて、誰を待っているか。blocked_by が空でない行が待たされている側
docker compose exec postgres psql -U stockfixer -d stockfixer -c "SELECT pid, state, wait_event_type, pg_blocking_pids(pid) AS blocked_by, xact_start, left(query, 80) AS query FROM pg_stat_activity WHERE datname = 'stockfixer' ORDER BY xact_start"

# スケジューラーのジョブ実行状況を確認
docker compose logs --tail 50 stockfixer | Select-String "開始|完了|ERROR"
```

- `pg_isready` が応答しない → `docker compose logs postgres` を見て、`docker compose up -d postgres` で起動する
- `blocked_by` に pid がある → その pid の行が原因の接続である。5-3 へ進む
- どちらでもない → プールの4本を同じプロセスの処理が使い切っている。重なっているジョブを探す

### 5-3. 復旧手順

1. **手動実行中のスクリプトを中断する**

   ホストで実行中なら、そのターミナルで Ctrl+C を押す。`docker exec` で実行中なら、別のターミナルで次の2つを順に行う。イメージに `pkill` と `ps` が在るとは限らないので、Python だけで行う。

   まず、手動のスクリプトの PID を調べる（見るだけで、何も止めない）。
   ```powershell
   docker exec stockfixer python -c "import glob; c = lambda p: open(f'/proc/{p}/cmdline', 'rb').read().decode().split(chr(0)); own = c(1); [print(p, ' '.join(c(p))) for p in (d.split('/')[2] for d in glob.glob('/proc/[0-9]*')) if any(a.endswith('.py') for a in c(p)) and c(p) != own]"
   ```
   常駐のスケジューラー（PID 1 の `python run_scheduler.py --with-bot`）は、一覧に出ない。`run_scheduler.py --run-now ...` は手動の実行なので出る。何も出なければ、手動のスクリプトは動いていない。途中で `FileNotFoundError` か `ProcessLookupError` になったら、調べる間に終わったプロセスがあるので、もう一度流す。

   次に、止めたい行の PID だけを指定して、Ctrl+C と同じ合図を送る。**PID 1 は指定しない**（スケジューラーと発注が止まる）。
   ```powershell
   # <PID> は上の一覧の先頭の数字
   docker exec stockfixer python -c "import os, signal; os.kill(<PID>, signal.SIGINT)"
   ```
   もう一度一覧を出し、消えたことを確かめる。しばらく待っても残っていれば、`signal.SIGINT` を `signal.SIGTERM` に替えて送る。

   学習の途中で止めたときは、モデルのファイルが書きかけで残ることがある（「4-3. モデルファイルのリストア」）。発注を含むもの（`run_auto_trade.py`、`run_scheduler.py --run-now paper` など）を止めたときは、手順5でやり直す前に、どこまで注文が入ったかを `paper_orders` で確かめる。

2. **スケジューラーのジョブ完了を待つ**
   ```powershell
   # リアルタイムで完了ログを監視
   docker compose logs -f | Select-String "完了|failed|ERROR"
   ```

3. **待っても外れないときは、原因の接続を切る**
   ```powershell
   # <PID> は 5-2 の blocked_by の値。その接続の書きかけのトランザクションは取り消される
   docker compose exec postgres psql -U stockfixer -d stockfixer -c "SELECT pg_terminate_backend(<PID>)"
   ```

4. **それでも戻らなければ `stockfixer` を再起動する**（プールとその接続が作り直される。`postgres` は再起動しなくてよい）
   ```powershell
   docker compose restart stockfixer

   # 起動確認
   Start-Sleep -Seconds 5
   docker ps --filter name=stockfixer --format "{{.Status}}"
   ```

5. **操作を再実行する**

### 5-4. 予防策

- スケジューラー稼働中の手動実行は `docker exec` 経由で**直列に1本ずつ**行う
- `docker exec` で複数コマンドを同時実行しない
- この文書の冒頭の「単一プロセス制約」を守る

### 5-5. エラー復旧

上記手順で回復しない場合は `docs/INCIDENT_RESPONSE.md` の「P1: 取引停止」「P2: 予測異常」のエスカレーションに従う。

---

## 関連ドキュメント

| ドキュメント | 内容 |
|---|---|
| [OPERATIONS.md](OPERATIONS.md) | 日常運用手順・Docker 操作・スケジュールジョブ一覧 |
| [INCIDENT_RESPONSE.md](INCIDENT_RESPONSE.md) | 障害レベル定義・初動対応・ポストモーテムテンプレート |
| [postgres_cutover.md](runbooks/postgres_cutover.md) | PostgreSQL への切り替えの記録・`pg_restore` の版の注意 |
| [LOCK_DETECTION_GUIDE.md](LOCK_DETECTION_GUIDE.md) | 並行処理のコードの検出ガイド（PostgreSQL への切り替え前の記述。障害の復旧には使わない） |
| [VERSIONING_POLICY.md](VERSIONING_POLICY.md) | セマンティックバージョニング判定基準 |

---

*Last updated: 2026-12-29*
