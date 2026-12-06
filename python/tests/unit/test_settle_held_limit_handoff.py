"""引け待ちの指値の件数の受け渡しと、締めの回が前の回の件数を持ち越さないことのテスト（#2698）"""

import unittest
from datetime import datetime
from unittest.mock import patch
from zoneinfo import ZoneInfo

from src.orchestration.jobs import settle_notify

_JST = ZoneInfo("Asia/Tokyo")


class _ClearHeldLimitMixin(unittest.TestCase):
    """前後のテストにモジュールの変数を残さない"""

    def setUp(self):
        settle_notify.take_held_limit_count()

    def tearDown(self):
        settle_notify.take_held_limit_count()


class TestHeldLimitCountHandoff(_ClearHeldLimitMixin):
    """record_held_limit_count と take_held_limit_count の受け渡し（#2307）"""

    def test_take_returns_recorded_count_then_none(self):
        """残した件数を1回だけ取り出し、続けて呼ぶと None を返す"""
        settle_notify.record_held_limit_count(3)
        self.assertEqual(settle_notify.take_held_limit_count(), 3)
        self.assertIsNone(settle_notify.take_held_limit_count())

    def test_record_none_clears(self):
        """None を残すと、前に残した件数を消す"""
        settle_notify.record_held_limit_count(4)
        settle_notify.record_held_limit_count(None)
        self.assertIsNone(settle_notify.take_held_limit_count())

    def test_record_converts_to_int(self):
        """数は int にして残す"""
        settle_notify.record_held_limit_count(2.0)  # type: ignore[arg-type]
        count = settle_notify.take_held_limit_count()
        self.assertEqual(count, 2)
        self.assertIs(type(count), int)

    def test_take_without_record_returns_none(self):
        """何も残していなければ None を返す"""
        self.assertIsNone(settle_notify.take_held_limit_count())


class TestSettleRetryDoesNotCarryOverHeldLimit(_ClearHeldLimitMixin):
    """締めの回は、前の回が残した引け待ちの件数を使わない（settle_retry の record_held_limit_count(None)）"""

    def _run_final(self, stale_count, held_in_db):
        from src.orchestration.jobs import settle_retry

        settle_notify.record_held_limit_count(stale_count)
        now = datetime(2026, 10, 22, 9, 55, tzinfo=_JST)
        with (
            patch.object(settle_retry, "count_pending_paper_orders", side_effect=[2, 2]),
            patch.object(settle_retry, "count_held_paper_limit_orders", return_value=held_in_db),
            # 件数を残さない偽の約定の処理
            patch.object(settle_retry, "run_daily_settle_orders", return_value=0),
            patch.object(settle_retry, "raise_if_settle_errors") as mock_raise,
            patch("src.reporting.discord.discord_utils.send_webhook_notification") as mock_notify,
            patch.object(settle_retry.logger, "warning"),
        ):
            settle_retry.run_daily_settle_retry(now=now)
        mock_raise.assert_called_once_with(0)
        mock_notify.assert_called_once()
        return mock_notify.call_args.args[1]

    def test_stale_smaller_count_is_not_used(self):
        """前の回の 0 件が残っていても、DB の指値の件数 1 件を使う"""
        message = self._run_final(stale_count=0, held_in_db=1)
        self.assertIn("指値の引け待ち 1 件", message)
        self.assertIn("当日の行が無い 1 件", message)

    def test_stale_larger_count_is_not_used(self):
        """前の回の 5 件が残っていても、5 を使わず 1 件と出す"""
        message = self._run_final(stale_count=5, held_in_db=1)
        self.assertIn("指値の引け待ち 1 件", message)
        self.assertNotIn("指値の引け待ち 5 件", message)

    def test_stale_count_is_consumed(self):
        """締めの回の後に、前の回の件数は残らない"""
        self._run_final(stale_count=5, held_in_db=1)
        self.assertIsNone(settle_notify.take_held_limit_count())
