"""
ユニットテスト: 翌朝のホライズン決済で手放す保有を選ぶ SQL（horizon_held._DUE_SQL、#3886）

tests/unit/conftest.py の autouse `_isolate_db` の接続で paper_orders に行を入れ、
実 Postgres の上で _read_due_codes を直に呼ぶ。

最後の BUY の選び方は、行を入れる順と order_id の順が期待と同じ銘柄と逆の銘柄の両方で
確かめる。片方だけだと、並びの向きが逆でもたまたま通ることがあるため。
"""

import unittest

from src.trading.brokers.base import OrderSide
from src.trading.execution.horizon_held import _read_due_codes
from src.utils.db._connection import _db_connection

_YESTERDAY = "2026-12-15"
_TODAY = "2026-12-16"
_TOMORROW = "2026-12-17"

_OLD_FILL = "2026-12-01 00:05:00"
_NEW_FILL = "2026-12-10 00:05:00"
_CREATED = "2026-12-01 00:00:00"
_CREATED_LATER = "2026-12-02 00:00:00"


class TestReadDueCodes(unittest.TestCase):
    def setUp(self):
        self._seq = 0
        with _db_connection() as con:
            con.execute("DELETE FROM paper_orders")

    def _insert(
        self,
        symbol: str,
        target_exit_date: str | None,
        filled_at: str | None = _OLD_FILL,
        side: OrderSide = OrderSide.BUY,
        status: str = "filled",
        created_at: str = _CREATED,
    ) -> None:
        """1行入れる。order_id は入れた順に大きくなる。"""
        self._seq += 1
        with _db_connection() as con:
            con.execute(
                "INSERT INTO paper_orders (order_id, symbol, side, qty, order_type, status, "
                "target_exit_date, filled_at, created_at) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                [
                    f"ORD-{self._seq:03d}",
                    symbol,
                    int(side),
                    100,
                    10,
                    status,
                    target_exit_date,
                    filled_at,
                    created_at,
                ],
            )

    def test_due_boundary_includes_today_and_excludes_tomorrow(self):
        self._insert("7203", _YESTERDAY)
        self._insert("8766", _TODAY)
        self._insert("9984", _TOMORROW)

        self.assertEqual(_read_due_codes(_TODAY), {"7203", "8766"})

    def test_newer_buy_not_due_hides_older_overdue_buy(self):
        self._insert("7203", _YESTERDAY, _OLD_FILL)
        self._insert("7203", _TOMORROW, _NEW_FILL)
        # 新しい約定の行を先に入れる
        self._insert("8766", _TOMORROW, _NEW_FILL)
        self._insert("8766", _YESTERDAY, _OLD_FILL)

        self.assertEqual(_read_due_codes(_TODAY), set())

    def test_newer_buy_due_today_wins_over_older_not_due_buy(self):
        self._insert("7203", _TOMORROW, _OLD_FILL)
        self._insert("7203", _TODAY, _NEW_FILL)
        # 新しい約定の行を先に入れる
        self._insert("8766", _TODAY, _NEW_FILL)
        self._insert("8766", _TOMORROW, _OLD_FILL)

        self.assertEqual(_read_due_codes(_TODAY), {"7203", "8766"})

    def test_latest_buy_without_due_date_is_not_returned(self):
        """最後の BUY の期限が NULL なら、古い BUY の切れた期限に戻らない。"""
        self._insert("7203", _YESTERDAY, _OLD_FILL)
        self._insert("7203", None, _NEW_FILL)
        self._insert("8766", None, _NEW_FILL)
        self._insert("8766", _YESTERDAY, _OLD_FILL)

        self.assertEqual(_read_due_codes(_TODAY), set())

    def test_row_with_filled_at_wins_over_null_filled_at(self):
        """filled_at が NULL の行は、作った時刻が後でも最後の BUY に選ばない。"""
        self._insert("7203", _TODAY, _OLD_FILL)
        self._insert("7203", _TOMORROW, None, created_at=_CREATED_LATER)
        self._insert("8766", _TOMORROW, None, created_at=_CREATED_LATER)
        self._insert("8766", _TODAY, _OLD_FILL)
        # 逆の向き: NULL の行の期限が切れていても返らない
        self._insert("9984", _TOMORROW, _OLD_FILL)
        self._insert("9984", _YESTERDAY, None, created_at=_CREATED_LATER)

        self.assertEqual(_read_due_codes(_TODAY), {"7203", "8766"})

    def test_same_filled_at_uses_later_created_at_then_larger_order_id(self):
        # created_at が後の行を先に入れる（order_id は小さい）
        self._insert("7203", _TODAY, created_at=_CREATED_LATER)
        self._insert("7203", _TOMORROW, created_at=_CREATED)
        self._insert("8766", _TOMORROW, created_at=_CREATED_LATER)
        self._insert("8766", _TODAY, created_at=_CREATED)
        # created_at も同じなら order_id の大きい行
        self._insert("9984", _TOMORROW)
        self._insert("9984", _TODAY)
        self._insert("6758", _TODAY)
        self._insert("6758", _TOMORROW)

        self.assertEqual(_read_due_codes(_TODAY), {"7203", "9984"})

    def test_pending_buy_is_ignored(self):
        # 約定前の BUY だけの銘柄は、期限が切れていても保有ではない
        self._insert("7203", _YESTERDAY, None, status="pending")
        # 状態の絞りだけを見るため、pending の行にも後の filled_at を入れる
        self._insert("8766", _TOMORROW, _OLD_FILL)
        self._insert("8766", _YESTERDAY, _NEW_FILL, status="pending")
        self._insert("9984", _TODAY, _OLD_FILL)
        self._insert("9984", _TOMORROW, _NEW_FILL, status="pending")

        self.assertEqual(_read_due_codes(_TODAY), {"9984"})

    def test_filled_sell_is_ignored(self):
        self._insert("7203", _YESTERDAY, side=OrderSide.SELL)
        self._insert("8766", _TOMORROW, _OLD_FILL)
        self._insert("8766", _YESTERDAY, _NEW_FILL, side=OrderSide.SELL)
        self._insert("9984", _TODAY, _OLD_FILL)
        self._insert("9984", _TOMORROW, _NEW_FILL, side=OrderSide.SELL)

        self.assertEqual(_read_due_codes(_TODAY), {"9984"})

    def test_suffix_is_stripped(self):
        self._insert("7203.T", _TODAY)
        self._insert("8766.T", _TOMORROW)

        self.assertEqual(_read_due_codes(_TODAY), {"7203"})

    def test_empty_table_returns_empty_set(self):
        self.assertEqual(_read_due_codes(_TODAY), set())


if __name__ == "__main__":
    unittest.main()
