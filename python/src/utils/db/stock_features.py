"""
stock_features テーブルの CRUD 操作

銘柄ごとのテクニカル指標・特徴量データを管理する。
"""

import json
from typing import Optional

import pandas as pd
import psycopg

from src.utils.data_path_utils import get_watchlist_path
from src.utils.db._bulk import bulk_insert
from src.utils.db._connection import _db_connection
from src.utils.db._feature_table_buffer import FeatureTableBuffer
from src.utils.db._read import coerce_object_numeric_columns
from src.utils.db.rule_results import load_open_position_symbols
from src.utils.db.symbol_master import guess_market
from src.utils.logger import get_logger

logger = get_logger(__name__)

# 数値化しない列（date は timestamp、market/symbol は呼び出し元で既に drop 済みだが念のため含める）
_NON_NUMERIC_COLUMNS = {"date", "market", "symbol"}

# 全件の読み込み（統合モデルの学習）は、1回で読むと psycopg が結果を丸ごと手元に溜め、
# float64 の DataFrame と合わせて 8GB のコンテナの上限を超えてプロセスが消える（#807）。
# サーバー側のカーソルで少しずつ読み、特徴量の列は float32 で持つ（XGBoost・LightGBM は
# 学習の中で float32 か区間に直すため、学習への影響は丸めの差だけ）。目的変数は精度を保つ
_LOAD_ALL_FETCH_ROWS = 10_000
_FLOAT64_COLUMNS = {"y"}


def _ensure_columns(con: psycopg.Connection, df: pd.DataFrame) -> None:
    """DataFrame の列が stock_features テーブルに存在しない場合 ALTER TABLE で追加する。

    型推定を行い、適切な SQL 型で列を追加する。
    stock_features は特徴量エンジニアリングで列が頻繁に増えるため、
    migrations一本化の原則の例外として動的ALTERを維持する。
    """
    existing_cols: set = set()
    try:
        result = con.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_name = 'stock_features'"
        ).fetchall()
        existing_cols = {row[0] for row in result}
    except Exception as e:
        logger.warning(f"stock_features カラム一覧取得失敗: {e}")

    reserved = {"market", "symbol", "row_num"}
    for col in df.columns:
        if col not in existing_cols and col not in reserved:
            dtype = df[col].dtype
            if pd.api.types.is_integer_dtype(dtype):
                sql_type = "BIGINT"
            elif pd.api.types.is_float_dtype(dtype):
                sql_type = "DOUBLE PRECISION"
            elif pd.api.types.is_bool_dtype(dtype):
                sql_type = "BOOLEAN"
            elif pd.api.types.is_datetime64_any_dtype(dtype):
                sql_type = "TIMESTAMP"
            else:
                sql_type = "VARCHAR"
            try:
                con.execute(
                    f'ALTER TABLE stock_features ADD COLUMN IF NOT EXISTS "{col}" {sql_type}'
                )
            except Exception:
                logger.warning(
                    "stock_features の列の追加に失敗: %s %s", col, sql_type, exc_info=True
                )


def upsert_stock_features(market: str, symbol: str, df: pd.DataFrame) -> None:
    """
    指定 market/symbol の特徴量データを保存する。
    既存データは DELETE してから INSERT する（べき等）。

    Args:
        market: マーケット識別子 (例: "us", "jp")
        symbol: 銘柄シンボル (例: "AAPL", "7203")
        df: 保存する DataFrame（市場・銘柄の全行）
    """
    save_df = df.copy()
    # DatetimeIndex を date 列として保存する（バックテスト等で日付が必要なため）
    if isinstance(save_df.index, pd.DatetimeIndex) and "date" not in save_df.columns:
        save_df = save_df.reset_index()
        first_col = save_df.columns[0]
        if first_col != "date":
            save_df = save_df.rename(columns={first_col: "date"})
    save_df["market"] = market
    save_df["symbol"] = symbol
    save_df["row_num"] = range(len(save_df))

    # 本番の接続は自動確定のため、書き込みが落ちると DELETE だけが残り、銘柄の全期間が消える。
    # 1つのトランザクションにして、落ちたら前の行を残す（#1340）
    with _db_connection() as con, con.transaction():
        _ensure_columns(con, save_df)
        con.execute(
            "DELETE FROM stock_features WHERE market = %s AND symbol = %s", [market, symbol]
        )
        bulk_insert(con, "stock_features", save_df)
    logger.info(f"DB保存完了: stock_features [{market}_{symbol}] ({len(save_df)}行)")


def load_stock_features(
    market: str, symbol: str, raise_on_error: bool = False
) -> Optional[pd.DataFrame]:
    """
    1銘柄分の特徴量を DB から取得する。

    Args:
        raise_on_error: True なら読み込みの例外を None にせず投げ、行が無いことと分ける（#1272）

    Returns:
        特徴量 DataFrame、データがなければ None
    """
    with _db_connection() as con:
        try:
            df = pd.read_sql(
                "SELECT * FROM stock_features "
                "WHERE market = %(market)s AND symbol = %(symbol)s ORDER BY row_num",
                con,
                params={"market": market, "symbol": symbol},
            )
        except Exception as e:
            logger.error(f"stock_features 読み込み失敗 [{market}_{symbol}]: {e}", exc_info=True)
            if raise_on_error:
                raise
            return None

    if df.empty:
        return None

    drop_cols = [c for c in ["market", "symbol", "row_num"] if c in df.columns]
    df = df.drop(columns=drop_cols)
    return coerce_object_numeric_columns(df, exclude=_NON_NUMERIC_COLUMNS)


def load_all_stock_features() -> pd.DataFrame:
    """
    全銘柄の特徴量を DB から取得する（統合モデル学習用）。

    Returns:
        全データを結合した DataFrame（market, symbol 列付き）
    """
    table: Optional[FeatureTableBuffer] = None
    with _db_connection() as con:
        try:
            with con.transaction():
                counted = con.execute("SELECT count(*) FROM stock_features").fetchone()
                with con.cursor(name="load_all_stock_features") as cur:
                    cur.execute("SELECT * FROM stock_features ORDER BY market, symbol, row_num")
                    columns = [d.name for d in cur.description or []]
                    while rows := cur.fetchmany(_LOAD_ALL_FETCH_ROWS):
                        chunk = _shrink_feature_chunk(pd.DataFrame(rows, columns=columns))
                        if table is None:
                            table = FeatureTableBuffer(chunk, int(counted[0]) if counted else 0)
                        table.append(chunk)
        except Exception as e:
            logger.error(f"stock_features 全件読み込み失敗: {e}", exc_info=True)
            return pd.DataFrame()

    if table is None:
        return pd.DataFrame()

    df = table.to_frame()
    logger.info(f"DB読み込み完了: stock_features ({len(df)}行)")
    return df


def _shrink_feature_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    """1回分の読み込みを、塊ごとに同じ型にそろえて小さくする。

    塊の中で全行 NULL の列は object で来るため、型は塊の中身でなく列の名前で決める。
    """
    chunk = chunk.drop(columns=[c for c in ["row_num"] if c in chunk.columns])
    for col in chunk.columns:
        if col == "date":
            chunk[col] = pd.to_datetime(chunk[col])
        elif col not in _NON_NUMERIC_COLUMNS:
            dtype = "float64" if col in _FLOAT64_COLUMNS else "float32"
            chunk[col] = pd.to_numeric(chunk[col], errors="coerce").astype(dtype)
    return chunk


def delete_stock_features(market: str, symbol: str) -> None:
    """指定 market/symbol のデータを削除する"""
    with _db_connection() as con:
        con.execute(
            "DELETE FROM stock_features WHERE market = %s AND symbol = %s", [market, symbol]
        )
    logger.info(f"DB削除完了: stock_features [{market}_{symbol}]")


def get_all_symbols() -> list:
    """
    stock_features テーブルに存在する全銘柄の (market, symbol) リストを返す。

    Returns:
        list of (market, symbol) tuples
    """
    with _db_connection() as con:
        try:
            result = con.execute(
                "SELECT DISTINCT market, symbol FROM stock_features ORDER BY market, symbol"
            ).fetchall()
            return [(row[0], row[1]) for row in result]
        except Exception as e:
            logger.error(f"stock_features 銘柄一覧取得失敗: {e}", exc_info=True)
            return []


def get_held_symbol_keys() -> list:
    """
    保有中か約定待ちの買いがある銘柄と空売りの建玉の銘柄を (market, symbol) で返す（#1615）。

    ウォッチリストから外れた保有にも日次の取得と予想を届かせるための読み。
    保有の表に market が無いため、コードの形から推す。
    読めない日は ERROR を出して空を返す（予想を丸ごと止めず、ウォッチリストだけで続ける）。

    Returns:
        list of (market, symbol) tuples
    """
    try:
        symbols = load_open_position_symbols()
    except Exception as e:
        logger.error(
            f"保有銘柄の読み込み失敗のためウォッチリストだけで続けます: {e}", exc_info=True
        )
        return []
    return sorted((guess_market(str(symbol)), str(symbol).upper()) for symbol in symbols)


def get_active_symbols() -> list:
    """
    stock_features に存在し、かつ現在の監視対象か保有中である銘柄のリストを返す。

    stock_features には上場廃止・改称した銘柄の履歴がそのまま残る。
    予測対象をここから素直に取ると廃止銘柄が Top10 に混ざるため
    （#717 の AVB が実際に2位に出た）、config/watchlist.json との
    積集合を取る。ウォッチリストから外れた保有は、売りと空売りの返済の
    判定に予想が要るので残す（#1615）。

    watchlist が読めない・空の場合は全銘柄を返す（フェイルオープン）。
    予測が丸ごと止まる方が、廃止銘柄が混ざるより遥かに重大なため。

    Returns:
        list of (market, symbol) tuples
    """
    all_symbols = get_all_symbols()

    try:
        with open(get_watchlist_path(), encoding="utf-8") as f:
            watchlist = json.load(f)
    except Exception as e:
        logger.error(f"watchlist 読み込み失敗のため全銘柄を対象にします: {e}", exc_info=True)
        return all_symbols

    allowed = {
        (str(market).lower(), str(symbol).upper())
        for market, symbols in watchlist.items()
        for symbol in symbols or []
    }
    if not allowed:
        logger.warning("watchlist が空のため全銘柄を対象にします")
        return all_symbols

    allowed.update(get_held_symbol_keys())
    active = [s for s in all_symbols if (str(s[0]).lower(), str(s[1]).upper()) in allowed]
    excluded = len(all_symbols) - len(active)
    if excluded:
        logger.info(f"監視対象外の {excluded} 銘柄を予測対象から除外しました")
    return active


def get_target_dates() -> list:
    """
    stock_features で目的変数 y が埋まった行の日付を、重複なしの古い順で返す。

    Returns:
        list of pd.Timestamp

    Raises:
        Exception: 読み込みの失敗（DB の例外）。日付が無いことと分ける
    """
    with _db_connection() as con:
        try:
            result = con.execute(
                "SELECT DISTINCT date FROM stock_features WHERE y IS NOT NULL ORDER BY date"
            ).fetchall()
        except Exception as e:
            logger.error(f"stock_features の日付一覧取得失敗: {e}", exc_info=True)
            raise
    return [pd.Timestamp(row[0]) for row in result if row[0] is not None]
