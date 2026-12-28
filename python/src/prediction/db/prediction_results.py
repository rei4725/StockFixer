"""prediction_results テーブルの CRUD 操作（shadow 比較含む）。"""

from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from src.prediction.types import PredictionResult
from src.utils.db._bulk import bulk_insert
from src.utils.db._connection import _db_connection
from src.utils.logger import get_logger
from src.utils.run_context import get_run_id

logger = get_logger(__name__)


def save_prediction_results(predicted_at: str, results: list[PredictionResult]) -> None:
    """
    予測結果を DB に保存する（Delete-Insert 方式）。
    対象銘柄・モデルバージョンの既存データを削除してから挿入する。
    削除と挿入は1つのトランザクションで行い、挿入が落ちたら削除も戻して例外を投げる。

    シャドーモード利用時は model_version フィールドを設定することで、
    production / challenger 両バージョンを同一テーブルに共存させられる。

    Args:
        predicted_at: 予測実行日時 (例: "20260213_142903")
        results: 予測結果のリスト
    """
    save_df = PredictionResult.to_dataframe(results)
    save_df["predicted_at"] = predicted_at

    # model_version が設定されていない行は 'production' をデフォルト値として使う
    if "model_version" not in save_df.columns:
        save_df["model_version"] = "production"
    else:
        save_df["model_version"] = save_df["model_version"].fillna("production")

    save_df["run_id"] = get_run_id()

    base_cols = [
        "market",
        "symbol",
        "predicted_at",
        "model_version",
        "run_id",
        "current_price",
        "avg_pred_price",
        "diff_ratio",
        "model_count",
        "confidence_ratio",
    ]
    multi_horizon_cols = [
        "avg_pred_price_3d",
        "avg_pred_price_5d",
        "avg_pred_price_10d",
        "diff_ratio_3d",
        "diff_ratio_5d",
        "diff_ratio_10d",
        "confluence_score",
    ]
    extra_cols = [c for c in multi_horizon_cols if c in save_df.columns]
    cols = base_cols + extra_cols

    save_df = save_df[[c for c in cols if c in save_df.columns]]
    for c in cols:
        if c not in save_df.columns:
            save_df[c] = None

    # 本番の接続は自動確定のため、消すと書くを1つのトランザクションにまとめ、
    # 書き込みが落ちたら DELETE も戻して前の回の行を残す（#1354）
    with _db_connection() as con, con.transaction():
        pairs = save_df[["market", "symbol", "model_version"]].drop_duplicates()
        for _, row in pairs.iterrows():
            con.execute(
                "DELETE FROM prediction_results WHERE market = %s AND symbol = %s"
                " AND model_version = %s",
                [row["market"], row["symbol"], row["model_version"]],
            )
        bulk_insert(con, "prediction_results", save_df, columns=cols)
    logger.info(f"DB保存完了: prediction_results [{predicted_at}] ({len(save_df)}行)")


def load_latest_prediction_timestamp(
    model_version: Optional[str] = None, raise_on_error: bool = False
) -> Optional[str]:
    """最新の predicted_at タイムスタンプを返す。なければ None。

    Args:
        raise_on_error: True なら読み込みの例外を None にせず投げ、行が無いことと分ける（#2391）
        model_version: 指定時はそのモデルバージョンの行に限定して最新を取る。
            None なら全バージョン横断で最新（従来互換）。

            prediction_results には production / challenger が同居しており、
            同一ランでも保存タイミングが異なるため predicted_at がバージョンごとに
            ズレる（production 保存後に challenger を保存する）。バージョンを
            指定せず「直近ラン」を特定しようとすると、別バージョンの新しい
            タイムスタンプを誤って掴んでしまう（C-1 対策）。
    """
    query = "SELECT DISTINCT predicted_at FROM prediction_results"
    params: list = []
    if model_version is not None:
        query += " WHERE model_version = %s"
        params.append(model_version)
    query += " ORDER BY predicted_at DESC LIMIT 1"

    with _db_connection() as con:
        try:
            result = con.execute(query, params).fetchone()
            return result[0] if result else None
        except Exception as e:
            logger.error(f"最新予測タイムスタンプ取得失敗: {e}", exc_info=True)
            if raise_on_error:
                raise
            return None


def load_run_stats_at(
    predicted_at: str, model_version: str = "production", raise_on_error: bool = False
) -> Optional[tuple[list[int], list[float]]]:
    """指定した predicted_at 時点の model_count / diff_ratio を返す。

    出力 invariant の急変チェック（B-1/B-2/B-3）が使う。prediction_results は
    銘柄ごとの最新1行だけを保持するスナップショットで、保存は Delete-Insert
    方式のため、保存後に「前回ラン」を探そうとしても今回ランが上書き済みで
    見つからない（C-1 対策）。そのため呼び出し元は **保存前** に、その時点の
    最新 predicted_at（＝比較したい前回ラン）を渡すこと。集計は行わず生の値を
    返す。中央値・標準偏差の計算は Python 側で行い、SQL 方言差を持ち込まない。

    Args:
        predicted_at: 対象ランの predicted_at（この時点そのものを対象にする。
            「これより前」を探す旧 load_previous_run_stats とは意味が異なる）
        model_version: 対象のモデルバージョン
        raise_on_error: True なら読み込みの例外を None にせず投げ、行が無いことと分ける（#2391）

    Returns:
        (model_counts, diff_ratios) のタプル。行が1件も無ければ None。

        NULL は行単位でペアを保ったまま除外する。旧 load_previous_run_stats は
        2つのリストを独立にフィルタしており、片方だけ NULL の行があると
        2リストの長さがズレる不具合を持っていた。
    """
    try:
        with _db_connection() as con:
            rows = con.execute(
                "SELECT model_count, diff_ratio FROM prediction_results "
                "WHERE predicted_at = %s AND model_version = %s",
                (predicted_at, model_version),
            ).fetchall()

        if not rows:
            logger.info("指定ランの統計なし: predicted_at=%s", predicted_at)
            return None

        pairs = [(r[0], r[1]) for r in rows if r[0] is not None and r[1] is not None]
        model_counts = [int(mc) for mc, _ in pairs]
        diff_ratios = [float(dr) for _, dr in pairs]
        logger.info("ラン統計を取得: predicted_at=%s 件数=%d", predicted_at, len(model_counts))
        return model_counts, diff_ratios
    except Exception as e:
        logger.error(f"ラン統計の取得失敗: {e}", exc_info=True)
        if raise_on_error:
            raise
        return None


def load_prediction_results(
    predicted_at: str = None,
    market: str = None,
    top_n: int = None,
    worst_n: int = None,
    limit: int = None,
    model_version: str = None,
    raise_on_error: bool = False,
) -> pd.DataFrame:
    """
    予測結果を DB から取得する。

    Args:
        predicted_at: 予測日時（None なら最新）。limit 指定時は全タイムスタンプから取得
        market: マーケットフィルタ（None なら全マーケット）
        top_n: 上位 N 件のみ取得（diff_ratio 降順）
        worst_n: 下位 N 件のみ取得（diff_ratio 昇順）
        limit: 取得件数上限。predicted_at=None のときは全タイムスタンプ対象で N 件取得
        model_version: モデルバージョンフィルタ（None なら全バージョン）
        raise_on_error: True なら読み込みの例外を空の表にせず投げ、行が無いことと分ける（#1282）

    Returns:
        予測結果 DataFrame
    """
    if limit is not None and predicted_at is None:
        # 全タイムスタンプから直近 N 件を取得（精度チェック用）
        query = "SELECT * FROM prediction_results"
        params: list = []
        conditions = []
        if market is not None:
            conditions.append("market = %s")
            params.append(market)
        if model_version is not None:
            conditions.append("model_version = %s")
            params.append(model_version)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY predicted_at DESC"
        query += f" LIMIT {int(limit)}"
        with _db_connection() as con:
            try:
                return pd.read_sql(query, con, params=params)
            except Exception as e:
                logger.error(f"prediction_results 読み込み失敗: {e}", exc_info=True)
                if raise_on_error:
                    raise
                return pd.DataFrame()

    if predicted_at is None:
        predicted_at = load_latest_prediction_timestamp()
        if predicted_at is None:
            return pd.DataFrame()

    query = "SELECT * FROM prediction_results WHERE predicted_at = %s"
    params = [predicted_at]

    if market is not None:
        query += " AND market = %s"
        params.append(market)

    if model_version is not None:
        query += " AND model_version = %s"
        params.append(model_version)

    # Postgres の DESC は既定で NULLS FIRST。diff_ratio が NULL の行が「上位」の先頭に
    # 来ないよう NULLS LAST を明示する（DuckDB 時代の既定と同じ並び。#748）
    if worst_n is not None:
        query += " ORDER BY diff_ratio ASC LIMIT %s"
        params.append(worst_n)
    elif top_n is not None:
        query += " ORDER BY diff_ratio DESC NULLS LAST LIMIT %s"
        params.append(top_n)
    else:
        query += " ORDER BY diff_ratio DESC NULLS LAST"

    with _db_connection() as con:
        try:
            return pd.read_sql(query, con, params=params)
        except Exception as e:
            logger.error(f"prediction_results 読み込み失敗: {e}", exc_info=True)
            if raise_on_error:
                raise
            return pd.DataFrame()


def load_prediction_markets(predicted_at: str = None) -> list:
    """
    指定タイムスタンプの予測結果に含まれるマーケット一覧を返す。

    Args:
        predicted_at: None なら最新

    Returns:
        マーケット名のリスト
    """
    if predicted_at is None:
        predicted_at = load_latest_prediction_timestamp()
        if predicted_at is None:
            return []

    with _db_connection() as con:
        try:
            result = con.execute(
                "SELECT DISTINCT market FROM prediction_results "
                "WHERE predicted_at = %s ORDER BY market",
                [predicted_at],
            ).fetchall()
            return [row[0] for row in result]
        except Exception as e:
            logger.error(f"予測マーケット一覧取得失敗: {e}", exc_info=True)
            return []


def load_latest_predictions_by_market(
    market: str, model_version: str = "production"
) -> pd.DataFrame:
    """
    指定マーケットについて銘柄ごとの最新予測を返す（発注パイプライン用）。

    旧 src/trading/execution/predictions.py の _load_latest_predictions を所有者である
    本モジュールへ移設したもの。

    model_version の行だけを見る。challenger の影の予測は production の後の時刻で
    保存されるので、絞らないと影のモデルの予測で本番の発注をする（#804）。

    その market と model_version の最新の回（MAX(predicted_at)。1回の予想は全銘柄に
    同じ predicted_at を付けて保存する）の行だけを返す。ウォッチリストから外れた銘柄や
    予想を飛ばした銘柄の前の回の行は表に残るので、返すと古い予想と値段で発注する（#1304）。

    Returns:
        columns: market, symbol, predicted_at, current_price, diff_ratio,
        confidence_ratio, diff_ratio_3d, diff_ratio_5d, diff_ratio_10d,
        confluence_score (desc order by diff_ratio)
    """
    with _db_connection() as con:
        latest_run = con.execute(
            "SELECT MAX(predicted_at) FROM prediction_results"
            " WHERE market = %s AND model_version = %s",
            [market, model_version],
        ).fetchone()
        df = pd.read_sql(
            """
            WITH latest AS (
                SELECT market, symbol, MAX(predicted_at) AS latest_at
                FROM prediction_results
                WHERE market = %s AND model_version = %s
                GROUP BY market, symbol
            )
            SELECT
                pr.market,
                pr.symbol,
                pr.predicted_at,
                pr.current_price,
                pr.diff_ratio,
                pr.confidence_ratio,
                pr.diff_ratio_3d,
                pr.diff_ratio_5d,
                pr.diff_ratio_10d,
                pr.confluence_score
            FROM prediction_results pr
            JOIN latest l
              ON pr.market = l.market AND pr.symbol = l.symbol AND pr.predicted_at = l.latest_at
            WHERE pr.diff_ratio IS NOT NULL AND pr.model_version = %s
            ORDER BY pr.diff_ratio DESC
            """,
            con,
            params=[market, model_version, model_version],
        )
    run_at = latest_run[0] if latest_run else None
    stale = df["predicted_at"] != run_at
    if stale.any():
        logger.warning(
            "最新の回に無い銘柄の古い予測を外す: market=%s model_version=%s 最新の回=%s"
            " 外した銘柄=%d",
            market,
            model_version,
            run_at,
            int(stale.sum()),
        )
    return df[~stale].reset_index(drop=True)


def load_recent_h1_ratios(
    market: str,
    runs: int = 60,
    model_name: str = "production",
    since: Optional[datetime] = None,
) -> pd.DataFrame:
    """銘柄ごとの直近の回の h1 の予想変化率の系列を返す（閾値の倍率用、#3854）。

    prediction_results は銘柄ごとに最新の回の行しか残さないので、過去の回の予想は
    prediction_accuracy の predicted_ratio（diff_ratio と同じ式）から読む。

    Args:
        since: この時刻より後の predicted_at の回だけを読む（production の版の境。
            tz が無ければ UTC とみなす）。None なら絞らない（#3906）

    Returns:
        columns: symbol, predicted_at, diff_ratio（predicted_at の昇順）
    """
    since_sql = ""
    params: list = [market, model_name]
    if since is not None:
        if since.tzinfo is not None:
            since = since.astimezone(timezone.utc)
        since_sql = "AND LEFT(REGEXP_REPLACE(predicted_at, '[^0-9]', '', 'g'), 14) > %s"
        params.append(since.strftime("%Y%m%d%H%M%S"))
    params += [int(runs), market, model_name]
    with _db_connection() as con:
        return pd.read_sql(
            f"""
            WITH recent AS (
                SELECT DISTINCT predicted_at
                FROM prediction_accuracy
                WHERE market = %s AND model_name = %s AND horizon = 1
                  {since_sql}
                ORDER BY predicted_at DESC
                LIMIT %s
            )
            SELECT pa.symbol, pa.predicted_at, pa.predicted_ratio AS diff_ratio
            FROM prediction_accuracy pa
            JOIN recent r ON pa.predicted_at = r.predicted_at
            WHERE pa.market = %s AND pa.model_name = %s AND pa.horizon = 1
              AND pa.predicted_ratio IS NOT NULL
            ORDER BY pa.predicted_at
            """,
            con,
            params=params,
        )


def load_shadow_comparison(
    market: str = None,
    symbol: str = None,
    production_version: str = "production",
    challenger_version: str = "challenger",
    limit: int = 1000,
) -> pd.DataFrame:
    """
    シャドーモードの production / challenger 両バージョンの予測結果を取得する。

    prediction_accuracy テーブルに実績が記録されていない場合は prediction_results から
    最新のスナップショットを返す。

    Args:
        market: マーケットフィルタ（None なら全マーケット）
        symbol: 銘柄フィルタ（None なら全銘柄）
        production_version: 本番バージョンのラベル（デフォルト "production"）
        challenger_version: チャレンジャーバージョンのラベル（デフォルト "challenger"）
        limit: 取得件数上限

    Returns:
        pd.DataFrame: 全列 + model_version 列を含む予測結果
    """
    query = """
        SELECT * FROM prediction_results
        WHERE model_version IN (%s, %s)
    """
    params: list = [production_version, challenger_version]

    if market is not None:
        query += " AND market = %s"
        params.append(market)
    if symbol is not None:
        query += " AND symbol = %s"
        params.append(symbol)

    query += " ORDER BY predicted_at DESC LIMIT %s"
    params.append(int(limit))

    with _db_connection() as con:
        try:
            return pd.read_sql(query, con, params=params)
        except Exception as e:
            logger.error(f"load_shadow_comparison 失敗: {e}", exc_info=True)
            return pd.DataFrame()
