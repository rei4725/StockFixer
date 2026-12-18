"""約定のやり直しの締めの回で、東証の休場日の据え置きを当日の行が無いに数えない（#3601）"""

import unittest
from datetime import datetime
from unittest.mock import patch
from zoneinfo import ZoneInfo

from src.orchestration.job_errors import NonRetryableJobError

_JST = ZoneInfo("Asia/Tokyo")
# 2026-12-31（木）は東証の休場日、2026-12-30（水）は営業日
_HOLIDAY_CUTOFF = datetime(2026, 12, 31, 9, 55, tzinfo=_JST)
_BUSINESS_CUTOFF = datetime(2026, 12, 30, 9, 55, tzinfo=_JST)


class TestSettleRetryJpHoliday(unittest.TestCase):
    """休場日の締めの回の知らせと失敗の扱い"""

    def _run(self, pending_counts, now, errors=0, held_this_run=0):
        from src.orchestration.jobs import settle_retry

        with (
            patch.object(settle_retry, "count_pending_paper_orders", side_effect=pending_counts),
            patch.object(settle_retry, "count_held_paper_limit_orders", return_value=0),
            patch.object(settle_retry, "run_daily_settle_orders", return_value=errors),
            patch.object(settle_retry, "take_held_limit_count", return_value=held_this_run),
            patch.object(settle_retry, "raise_if_settle_errors") as mock_raise,
            patch("src.reporting.discord.discord_utils.send_webhook_notification") as mock_notify,
            patch.object(settle_retry.logger, "warning") as mock_warning,
            patch.object(settle_retry.logger, "info") as mock_info,
        ):
            settle_retry.run_daily_settle_retry(now=now)
        return mock_notify, mock_warning, mock_info, mock_raise

    def test_holiday_held_no_bar_logs_info_only(self):
        """休場日の締めの回で据え置きだけが残っても、WARNING と知らせを出さず INFO を出す"""
        notify, warning, info, raise_ = self._run([2, 2], _HOLIDAY_CUTOFF)
        notify.assert_not_called()
        warning.assert_not_called()
        logged = " ".join(str(a) for c in info.call_args_list for a in c.args)
        self.assertIn("休場日", logged)
        raise_.assert_called_once_with(0)

    def test_business_day_missing_bar_still_warns(self):
        """営業日の締めの回で当日の行が無い据え置きが残れば、今までどおり WARNING と知らせを出す"""
        notify, warning, _, _ = self._run([2, 2], _BUSINESS_CUTOFF)
        notify.assert_called_once()
        warning.assert_called_once()
        self.assertIn("当日の行が無い 2 件", notify.call_args.args[1])

    def test_holiday_errors_still_fail_job(self):
        """休場日でも例外の注文が残れば、ジョブを失敗にする"""
        from src.orchestration.jobs import settle_retry

        with self.assertRaises(NonRetryableJobError):
            with (
                patch.object(settle_retry, "count_pending_paper_orders", side_effect=[2, 2]),
                patch.object(settle_retry, "count_held_paper_limit_orders", return_value=0),
                patch.object(settle_retry, "run_daily_settle_orders", return_value=1),
                patch.object(settle_retry, "take_held_limit_count", return_value=0),
                patch("src.reporting.discord.discord_utils.send_webhook_notification"),
            ):
                settle_retry.run_daily_settle_retry(now=_HOLIDAY_CUTOFF)

    def test_holiday_errors_are_reported_without_missing_bar(self):
        """休場日に例外が残った回は知らせを出すが、据え置きを当日の行が無いに数えない"""
        notify, warning, _, raise_ = self._run([2, 2], _HOLIDAY_CUTOFF, errors=1)
        notify.assert_called_once()
        warning.assert_called_once()
        message = notify.call_args.args[1]
        self.assertIn("約定処理の例外 1 件", message)
        self.assertIn("当日の行が無い 0 件", message)
        self.assertIn("休場日の据え置き 1 件", message)
        raise_.assert_called_once_with(1)
