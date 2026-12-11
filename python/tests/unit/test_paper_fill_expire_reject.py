"""paper/fill.py の expire_pending と reject_if_short_of_cash の単体テスト（#3024）"""

from typing import Any
from unittest.mock import MagicMock

from src.trading.brokers.base import OrderSide
from src.trading.brokers.paper.fill import expire_pending, reject_if_short_of_cash


def _con(*fetchone_values: Any) -> MagicMock:
    """execute(...).fetchone() が順に値を返す接続の偽物"""
    con = MagicMock()
    con.execute.return_value.fetchone.side_effect = list(fetchone_values)
    return con


def _sqls(con: MagicMock) -> list[str]:
    return [c.args[0] for c in con.execute.call_args_list]


class TestExpirePending:
    def test_buy_is_expired(self) -> None:
        con = _con(("o1",))
        assert expire_pending(con, "o1", "7203", int(OrderSide.BUY), 100, 990.0) is True
        sqls = _sqls(con)
        assert "UPDATE paper_orders SET status='expired' WHERE order_id=%s" in sqls
        assert not any("paper_short_positions" in s for s in sqls)

    def test_short_is_expired_and_registration_undone(self) -> None:
        # 押さえ → 失効 → 仮登録の読み（300株 @ 1000）→ 100株 @ 1010 を戻す
        con = _con(("o1",), (300, 1000.0, None))
        assert expire_pending(con, "o1", "7203", int(OrderSide.SHORT), 100, 1010.0) is True
        calls = con.execute.call_args_list
        assert calls[1].args == (
            "UPDATE paper_orders SET status='expired' WHERE order_id=%s",
            ["o1"],
        )
        last = calls[-1].args
        assert last[0].startswith("UPDATE paper_short_positions SET qty=%s")
        assert last[1][0] == 200
        assert last[1][1] == (1000.0 * 300 - 1010.0 * 100) / 200
        assert last[1][2] == "7203"

    def test_not_claimed_writes_nothing(self) -> None:
        con = _con(None)
        assert expire_pending(con, "o1", "7203", int(OrderSide.SHORT), 100, 1010.0) is False
        assert con.execute.call_count == 1
        assert "FOR UPDATE" in _sqls(con)[0]


class TestRejectIfShortOfCash:
    def test_short_of_cash_rejects_and_returns_text(self) -> None:
        con = _con((50000.0,))
        got = reject_if_short_of_cash(con, "o1", "7203", int(OrderSide.BUY), 100, 1000.0)
        assert got == "要 100000 / 残 50000"
        assert con.execute.call_args_list[-1].args == (
            "UPDATE paper_orders SET status='rejected' WHERE order_id=%s",
            ["o1"],
        )

    def test_enough_cash_writes_nothing(self) -> None:
        con = _con((100000.0,))
        assert reject_if_short_of_cash(con, "o1", "7203", int(OrderSide.BUY), 100, 1000.0) is None
        assert _sqls(con) == ["SELECT balance FROM paper_balance LIMIT 1"]

    def test_not_buy_reads_and_writes_nothing(self) -> None:
        con = _con((1.0,))
        for side in (OrderSide.SELL, OrderSide.SHORT, OrderSide.SHORT_COVER):
            assert reject_if_short_of_cash(con, "o1", "7203", int(side), 100, 1000.0) is None
        con.execute.assert_not_called()
