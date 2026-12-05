"""
PostgreSQL メンテナンス（VACUUM）モジュール

DuckDB版は物理ファイルの再構築（ATTACH+コピー+ファイル入れ替え）を行っていたが、
Postgresでは VACUUM (ANALYZE) が対応する肥大化対策になる。
VACUUM はトランザクションブロック内では実行できないため、autocommit接続を使う。

普通の VACUUM は空いた場所を表の中で使い回せるようにするだけで、ディスクは OS に返らない。
全行を消して入れ直す表（銘柄ごとの Delete-Insert・retention の大量削除）は、それで
実データの何倍にも膨らむ。2026-12-05 には実データ 4.4 GB に対して DB が 39 GB あった
（shap_values は 76 MB の中身に 15 GB）。そこで FULL_VACUUM_TABLES の表だけ
VACUUM (FULL) で詰め直す。FULL は表を排他ロックするが、3表で1分ほどで終わる。
"""

import psycopg

from src.utils.data_path_utils import get_database_url
from src.utils.logger import get_logger

logger = get_logger(__name__)

# 全行の入れ替えや大量削除で膨らみ、普通の VACUUM ではディスクが戻らない表
FULL_VACUUM_TABLES: tuple[str, ...] = (
    "shap_values",
    "feature_selection_log",
    "stock_features",
)


def vacuum_database() -> None:
    """DB全体に VACUUM (ANALYZE) を実行し、膨らむ表を VACUUM (FULL) で詰め直す。"""
    con = psycopg.connect(get_database_url(), autocommit=True)
    try:
        con.execute("VACUUM (ANALYZE)")
        logger.info("VACUUM (ANALYZE) 完了")
        for table in FULL_VACUUM_TABLES:
            try:
                con.execute(f"VACUUM (FULL, ANALYZE) {table}")
                logger.info("VACUUM (FULL, ANALYZE) 完了: %s", table)
            except Exception as e:
                # 1表が落ちても残りの表は詰める
                logger.warning("VACUUM (FULL) 失敗 %s: %s", table, e, exc_info=True)
    finally:
        con.close()
