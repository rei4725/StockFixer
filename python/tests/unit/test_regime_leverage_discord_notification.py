"""ユニットテスト: レジームレバレッジ戦略の建てた・決済した回の Discord 知らせ（#3078）"""

import unittest
from unittest.mock import patch

_NOTIFY = "src.reporting.discord.notifications_regime_leverage.send_regime_leverage_report"
_WEEKLY = "src.trading.regime_leverage_strategy.service.run_regime_leverage_weekly_check"
_DAILY = "src.trading.regime_leverage_strategy.service.run_regime_leverage_daily_margin_check"
_ADAPTER = "src.infrastructure.yfinance_market_data_adapter.YFinanceMarketDataAdapter"


def _decision(action="entry", reason="regime_entry", **overrides):
    from src.trading.regime_leverage_strategy.types import RegimeLeverageDecision

    values = {
        "action": action,
        "reason": reason,
        "spy_price_usd": 500.0,
        "usdjpy_rate": 150.0,
        "shares": 10.0,
        "entry_date": None,
        "entry_price_jpy": None,
        "entry_commission_jpy": None,
        "equity_at_entry_jpy": None,
        "stop_price_jpy": None,
        "equity_now_jpy": 1_000_000.0,
        "maintenance_ratio": None,
    }
    values.update(overrides)
    return RegimeLeverageDecision(**values)


class TestSendRegimeLeverageReport(unittest.TestCase):
    @patch(
        "src.reporting.discord.notifications_regime_leverage.send_status_fields",
        return_value=True,
    )
    def test_entry_sends_reason_and_equity(self, mock_send):
        from src.reporting.discord.discord_notification_specs import REGIME_LEVERAGE_ENTRY
        from src.reporting.discord.notifications_regime_leverage import (
            send_regime_leverage_report,
        )

        result = send_regime_leverage_report(
            action="entry",
            reason="regime_entry",
            shares=10.0,
            spy_price_usd=500.0,
            usdjpy_rate=150.0,
            equity_now_jpy=1_000_000.0,
            stop_price_jpy=70_000.0,
        )

        self.assertTrue(result)
        mock_send.assert_called_once()
        spec, fields = mock_send.call_args[0][0], mock_send.call_args[0][1]
        self.assertEqual(spec, REGIME_LEVERAGE_ENTRY)
        values = {f["name"]: f["value"] for f in fields}
        self.assertEqual(values["📌 理由"], "上げの流れで建てた")
        self.assertIn("¥1,000,000", values["評価額"])
        self.assertIn("¥70,000", values["損切りの線"])
        self.assertNotIn("維持率", values)

    @patch(
        "src.reporting.discord.notifications_regime_leverage.send_status_fields",
        return_value=True,
    )
    def test_exit_shows_change_from_entry_and_maintenance_ratio(self, mock_send):
        from src.reporting.discord.discord_notification_specs import REGIME_LEVERAGE_EXIT
        from src.reporting.discord.notifications_regime_leverage import (
            send_regime_leverage_report,
        )

        send_regime_leverage_report(
            action="exit",
            reason="margin_call",
            shares=0.0,
            spy_price_usd=480.0,
            usdjpy_rate=149.0,
            equity_now_jpy=900_000.0,
            equity_at_entry_jpy=1_000_000.0,
            maintenance_ratio=0.24,
        )

        spec, fields = mock_send.call_args[0][0], mock_send.call_args[0][1]
        self.assertEqual(spec, REGIME_LEVERAGE_EXIT)
        values = {f["name"]: f["value"] for f in fields}
        self.assertEqual(values["📌 理由"], "追証で決済")
        self.assertIn("-10.00%", values["建てたときの評価額"])
        self.assertIn("24.0%", values["維持率"])

    @patch(
        "src.reporting.discord.notifications_regime_leverage.send_status_fields",
        return_value=True,
    )
    def test_unknown_reason_is_shown_as_is(self, mock_send):
        from src.reporting.discord.notifications_regime_leverage import (
            send_regime_leverage_report,
        )

        send_regime_leverage_report(
            action="exit",
            reason="something_new",
            shares=0.0,
            spy_price_usd=480.0,
            usdjpy_rate=149.0,
            equity_now_jpy=900_000.0,
        )

        values = {f["name"]: f["value"] for f in mock_send.call_args[0][1]}
        self.assertEqual(values["📌 理由"], "something_new")


class TestWeeklyJobNotice(unittest.TestCase):
    @patch(_NOTIFY)
    @patch(_WEEKLY)
    @patch(_ADAPTER)
    def test_entry_notifies_once_with_reason_and_equity(self, _adapter, mock_run, mock_notify):
        from src.orchestration.jobs.periodic import run_regime_leverage_weekly_job

        mock_run.return_value = _decision(
            action="entry", reason="regime_entry", stop_price_jpy=70_000.0
        )

        run_regime_leverage_weekly_job()

        mock_notify.assert_called_once()
        kwargs = mock_notify.call_args.kwargs
        self.assertEqual(kwargs["action"], "entry")
        self.assertEqual(kwargs["reason"], "regime_entry")
        self.assertEqual(kwargs["equity_now_jpy"], 1_000_000.0)
        self.assertEqual(kwargs["stop_price_jpy"], 70_000.0)

    @patch(_NOTIFY)
    @patch(_WEEKLY)
    @patch(_ADAPTER)
    def test_exit_notifies_once(self, _adapter, mock_run, mock_notify):
        from src.orchestration.jobs.periodic import run_regime_leverage_weekly_job

        mock_run.return_value = _decision(
            action="exit", reason="regime_flip", shares=0.0, equity_at_entry_jpy=950_000.0
        )

        run_regime_leverage_weekly_job()

        mock_notify.assert_called_once()
        kwargs = mock_notify.call_args.kwargs
        self.assertEqual(kwargs["reason"], "regime_flip")
        self.assertEqual(kwargs["equity_at_entry_jpy"], 950_000.0)

    @patch(_NOTIFY)
    @patch(_WEEKLY)
    @patch(_ADAPTER)
    def test_noop_does_not_notify(self, _adapter, mock_run, mock_notify):
        from src.orchestration.jobs.periodic import run_regime_leverage_weekly_job

        mock_run.return_value = _decision(action="noop", reason="weekly_noop")

        run_regime_leverage_weekly_job()

        mock_notify.assert_not_called()

    @patch(_NOTIFY, side_effect=Exception("webhook down"))
    @patch(_WEEKLY)
    @patch(_ADAPTER)
    def test_notice_failure_does_not_fail_job(self, _adapter, mock_run, mock_notify):
        from src.orchestration.jobs.periodic import run_regime_leverage_weekly_job

        mock_run.return_value = _decision(action="entry", reason="regime_entry")

        with self.assertLogs("src.orchestration.jobs.periodic", level="ERROR"):
            run_regime_leverage_weekly_job()

        mock_notify.assert_called_once()


class TestDailyJobNotice(unittest.TestCase):
    @patch(_NOTIFY)
    @patch(_DAILY)
    @patch(_ADAPTER)
    def test_exit_notifies_once_with_reason_and_equity(self, _adapter, mock_run, mock_notify):
        from src.orchestration.jobs.periodic import run_regime_leverage_daily_margin_job

        mock_run.return_value = _decision(
            action="exit",
            reason="initial_stop",
            shares=0.0,
            equity_now_jpy=880_000.0,
            maintenance_ratio=0.5,
        )

        run_regime_leverage_daily_margin_job()

        mock_notify.assert_called_once()
        kwargs = mock_notify.call_args.kwargs
        self.assertEqual(kwargs["action"], "exit")
        self.assertEqual(kwargs["reason"], "initial_stop")
        self.assertEqual(kwargs["equity_now_jpy"], 880_000.0)
        self.assertEqual(kwargs["maintenance_ratio"], 0.5)

    @patch(_NOTIFY)
    @patch(_DAILY)
    @patch(_ADAPTER)
    def test_none_does_not_notify(self, _adapter, mock_run, mock_notify):
        from src.orchestration.jobs.periodic import run_regime_leverage_daily_margin_job

        mock_run.return_value = None

        run_regime_leverage_daily_margin_job()

        mock_notify.assert_not_called()

    @patch(_NOTIFY)
    @patch(_DAILY)
    @patch(_ADAPTER)
    def test_noop_does_not_notify(self, _adapter, mock_run, mock_notify):
        from src.orchestration.jobs.periodic import run_regime_leverage_daily_margin_job

        mock_run.return_value = _decision(action="noop", reason="daily_noop")

        run_regime_leverage_daily_margin_job()

        mock_notify.assert_not_called()

    @patch(_NOTIFY, side_effect=Exception("webhook down"))
    @patch(_DAILY)
    @patch(_ADAPTER)
    def test_notice_failure_does_not_fail_job(self, _adapter, mock_run, mock_notify):
        from src.orchestration.jobs.periodic import run_regime_leverage_daily_margin_job

        mock_run.return_value = _decision(action="exit", reason="margin_call", shares=0.0)

        with self.assertLogs("src.orchestration.jobs.periodic", level="ERROR"):
            run_regime_leverage_daily_margin_job()

        mock_notify.assert_called_once()


if __name__ == "__main__":
    unittest.main()
