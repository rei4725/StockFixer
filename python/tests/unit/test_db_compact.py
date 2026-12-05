"""PostgreSQL メンテナンス（VACUUM）の単体テスト。

- vacuum_database() が VACUUM (ANALYZE) を実行すること
- VACUUM はトランザクションブロック内で実行できないため、autocommit=True の
  新規接続を使っていること
"""

from unittest.mock import MagicMock, patch

from src.utils.db.compact import vacuum_database


def test_vacuum_database_executes_vacuum_analyze():
    mock_con = MagicMock()
    with patch("src.utils.db.compact.psycopg.connect", return_value=mock_con) as mock_connect:
        vacuum_database()

    assert mock_con.execute.call_args_list[0].args[0] == "VACUUM (ANALYZE)"
    mock_con.close.assert_called_once()
    # VACUUM はトランザクションブロック内では実行できないため、
    # autocommit=True の接続を使っていることを保証する。
    assert mock_connect.call_args.kwargs.get("autocommit") is True


def test_vacuum_database_closes_connection_even_on_failure():
    mock_con = MagicMock()
    mock_con.execute.side_effect = RuntimeError("boom")
    with patch("src.utils.db.compact.psycopg.connect", return_value=mock_con):
        try:
            vacuum_database()
        except RuntimeError:
            pass
        else:
            raise AssertionError("RuntimeError が伝播しなかった")

    mock_con.close.assert_called_once()


def test_vacuum_database_rewrites_churned_tables_with_full():
    """全行を消して入れ直す表は普通の VACUUM ではディスクが戻らないため、FULL で詰め直す。

    2026-12-05: 実データ 4.4 GB に対し DB が 39 GB まで膨らんでいた（shap_values 76 MB → 15 GB）。
    """
    from src.utils.db.compact import FULL_VACUUM_TABLES

    mock_con = MagicMock()
    with patch("src.utils.db.compact.psycopg.connect", return_value=mock_con):
        vacuum_database()

    calls = [c.args[0] for c in mock_con.execute.call_args_list]
    assert calls[0] == "VACUUM (ANALYZE)"
    assert calls[1:] == [f"VACUUM (FULL, ANALYZE) {t}" for t in FULL_VACUUM_TABLES]
    assert {"stock_features", "shap_values", "feature_selection_log"} <= set(FULL_VACUUM_TABLES)


def test_vacuum_full_failure_on_one_table_does_not_stop_the_rest():
    from src.utils.db.compact import FULL_VACUUM_TABLES

    mock_con = MagicMock()

    def _execute(sql):
        if sql == f"VACUUM (FULL, ANALYZE) {FULL_VACUUM_TABLES[0]}":
            raise RuntimeError("lock timeout")
        return MagicMock()

    mock_con.execute.side_effect = _execute
    with patch("src.utils.db.compact.psycopg.connect", return_value=mock_con):
        vacuum_database()

    calls = [c.args[0] for c in mock_con.execute.call_args_list]
    assert calls[-1] == f"VACUUM (FULL, ANALYZE) {FULL_VACUUM_TABLES[-1]}"
    mock_con.close.assert_called_once()
