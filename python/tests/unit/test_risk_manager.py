"""
ユニットテスト: RiskManager

外部依存（DuckDB・Broker）はすべて MagicMock で差し替える。
"""

import os
import unittest
from contextlib import contextmanager
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

from src.trading.brokers.base import BrokerBase, OrderSide
from src.trading.risk_manager import (
    MAX_CONSECUTIVE_LOSSES,
    MAX_DAILY_LOSS_RATE,
    MAX_POSITION_RATE,
    MAX_POSITIONS,
    RiskManager,
)


@pytest.fixture(autouse=True)
def _no_real_vix_fetch():
    """calc_position_size が実 yfinance で ^VIX を読みに行かないようにする（#823）。

    既定では取れない扱いにし（lag1 に戻る道）、最新の終値を見るテストは個別に patch する。
    """
    with patch("yfinance.Ticker", side_effect=RuntimeError("unit テストでは ^VIX を読まない")):
        yield


def _make_broker(balance: float = 1_000_000.0, positions: list | None = None) -> MagicMock:
    broker = MagicMock(spec=BrokerBase)
    broker.broker_name = "paper"
    broker.get_balance.return_value = balance
    broker.get_positions.return_value = positions or []
    return broker


class TestRiskManagerIsAllowed(unittest.TestCase):
    """is_trading_allowed() のゲートチェックテスト"""

    def _make_risk(self, broker, daily_loss=0.0, consecutive=0):
        risk = RiskManager(broker)
        risk._get_daily_realized_loss = MagicMock(return_value=daily_loss)
        risk._get_consecutive_losses = MagicMock(return_value=consecutive)
        return risk

    def test_all_clear_returns_true(self):
        broker = _make_broker()
        risk = self._make_risk(broker)
        self.assertTrue(risk.is_trading_allowed())

    def test_daily_loss_exceed_blocks(self):
        balance = 1_000_000.0
        broker = _make_broker(balance=balance)
        # 損失が残高の2%ちょうど → ブロック
        loss = balance * MAX_DAILY_LOSS_RATE
        risk = self._make_risk(broker, daily_loss=loss)
        self.assertFalse(risk.is_trading_allowed())

    def test_daily_loss_status_contains_reason(self):
        balance = 1_000_000.0
        broker = _make_broker(balance=balance)
        loss = balance * MAX_DAILY_LOSS_RATE
        risk = self._make_risk(broker, daily_loss=loss)

        status = risk.evaluate_trading_gate()

        self.assertFalse(status.is_allowed)
        self.assertTrue(status.stop_active)
        self.assertEqual(status.reason_code, "daily_loss_limit")
        self.assertIn("日次損失上限", status.reason)
        self.assertEqual(status.daily_loss, loss)

    def test_daily_loss_guard_can_be_disabled_by_env(self):
        balance = 1_000_000.0
        broker = _make_broker(balance=balance)
        loss = balance * MAX_DAILY_LOSS_RATE * 3
        risk = self._make_risk(broker, daily_loss=loss)

        with patch.dict("os.environ", {"DISABLE_DAILY_LOSS_GUARD": "1"}, clear=False):
            status = risk.evaluate_trading_gate()

        self.assertTrue(status.is_allowed)
        self.assertIsNone(status.daily_loss_limit)
        risk._get_daily_realized_loss.assert_not_called()

    def test_daily_loss_rate_can_be_overridden_by_env(self):
        balance = 1_000_000.0
        broker = _make_broker(balance=balance)
        risk = self._make_risk(broker, daily_loss=15_000.0)

        with patch.dict("os.environ", {"MAX_DAILY_LOSS_RATE": "0.01"}, clear=False):
            status = risk.evaluate_trading_gate()

        self.assertFalse(status.is_allowed)
        self.assertEqual(status.daily_loss_limit, 10_000.0)

    def test_consecutive_loss_blocks(self):
        broker = _make_broker()
        risk = self._make_risk(broker, consecutive=MAX_CONSECUTIVE_LOSSES)
        self.assertFalse(risk.is_trading_allowed())

    def test_max_positions_blocks_new_buy(self):
        positions = [{"symbol": f"100{i}", "qty": 100} for i in range(MAX_POSITIONS)]
        broker = _make_broker(positions=positions)
        risk = self._make_risk(broker)
        # 保有銘柄数が上限に達しているので False
        self.assertFalse(risk.is_trading_allowed())

    def test_under_limit_returns_true(self):
        positions = [{"symbol": "7203", "qty": 100}]
        broker = _make_broker(positions=positions)
        risk = self._make_risk(broker)
        self.assertTrue(risk.is_trading_allowed())


class TestRiskManagerDailyLossRateEnv(unittest.TestCase):
    """_resolve_daily_loss_rate の環境変数の枝（#2214）。

    両方の環境変数を毎回 patch.dict の中で明示して、ホストの値とほかのテストに漏らさない。
    """

    BALANCE = 1_000_000.0

    def _gate(self, env: dict[str, str], daily_loss: float):
        broker = _make_broker(balance=self.BALANCE)
        risk = RiskManager(broker)
        risk._get_daily_realized_loss = MagicMock(return_value=daily_loss)
        risk._get_consecutive_losses = MagicMock(return_value=0)
        with patch.dict("os.environ", env, clear=False):
            return risk.evaluate_trading_gate()

    def test_unreadable_or_empty_rate_falls_back_to_default(self):
        loss = self.BALANCE * MAX_DAILY_LOSS_RATE
        for raw in ("abc", "", "   "):
            with self.subTest(raw=raw):
                status = self._gate(
                    {"MAX_DAILY_LOSS_RATE": raw, "DISABLE_DAILY_LOSS_GUARD": ""}, loss
                )
                self.assertEqual(status.daily_loss_limit, self.BALANCE * MAX_DAILY_LOSS_RATE)
                self.assertFalse(status.is_allowed)
                self.assertEqual(status.reason_code, "daily_loss_limit")

    def test_non_finite_or_too_large_rate_falls_back_to_default(self):
        """nan・inf・1 以上の率は既定値に戻し、WARNING を1行出す（#2250）。"""
        loss = self.BALANCE * MAX_DAILY_LOSS_RATE
        for raw in ("nan", "inf", "2"):
            with self.subTest(raw=raw):
                with patch("src.trading.risk_manager.logger") as mock_logger:
                    status = self._gate(
                        {"MAX_DAILY_LOSS_RATE": raw, "DISABLE_DAILY_LOSS_GUARD": ""}, loss
                    )
                self.assertEqual(status.daily_loss_limit, self.BALANCE * MAX_DAILY_LOSS_RATE)
                self.assertFalse(status.is_allowed)
                self.assertEqual(status.reason_code, "daily_loss_limit")
                rate_warnings = [
                    c
                    for c in mock_logger.warning.call_args_list
                    if "MAX_DAILY_LOSS_RATE" in str(c.args[0])
                ]
                self.assertEqual(len(rate_warnings), 1)

    def test_zero_or_negative_rate_disables_guard(self):
        loss = self.BALANCE * MAX_DAILY_LOSS_RATE * 3
        for raw in ("0", "-0.01"):
            with self.subTest(raw=raw):
                status = self._gate(
                    {"MAX_DAILY_LOSS_RATE": raw, "DISABLE_DAILY_LOSS_GUARD": ""}, loss
                )
                self.assertIsNone(status.daily_loss_limit)
                self.assertTrue(status.is_allowed)

    def test_disable_flag_truthy_values_disable_guard(self):
        loss = self.BALANCE * MAX_DAILY_LOSS_RATE * 3
        for raw in ("true", "YES", " on "):
            with self.subTest(raw=raw):
                status = self._gate(
                    {"DISABLE_DAILY_LOSS_GUARD": raw, "MAX_DAILY_LOSS_RATE": ""}, loss
                )
                self.assertIsNone(status.daily_loss_limit)
                self.assertTrue(status.is_allowed)

    def test_disable_flag_falsy_values_keep_guard(self):
        loss = self.BALANCE * MAX_DAILY_LOSS_RATE
        for raw in ("0", "no"):
            with self.subTest(raw=raw):
                status = self._gate(
                    {"DISABLE_DAILY_LOSS_GUARD": raw, "MAX_DAILY_LOSS_RATE": ""}, loss
                )
                self.assertEqual(status.daily_loss_limit, self.BALANCE * MAX_DAILY_LOSS_RATE)
                self.assertFalse(status.is_allowed)
                self.assertEqual(status.reason_code, "daily_loss_limit")

    def test_env_is_restored_after_patch(self):
        before = (os.environ.get("MAX_DAILY_LOSS_RATE"), os.environ.get("DISABLE_DAILY_LOSS_GUARD"))
        self._gate({"MAX_DAILY_LOSS_RATE": "abc", "DISABLE_DAILY_LOSS_GUARD": "true"}, 0.0)
        after = (os.environ.get("MAX_DAILY_LOSS_RATE"), os.environ.get("DISABLE_DAILY_LOSS_GUARD"))
        self.assertEqual(before, after)


class TestRiskManagerCalcPositionSize(unittest.TestCase):
    """calc_position_size() のポジションサイジングテスト"""

    def _make_risk(self, balance=2_000_000.0):
        broker = _make_broker(balance=balance)
        risk = RiskManager(broker)
        risk.get_current_dd_ratio = MagicMock(return_value=0.0)
        return risk

    def test_returns_multiple_of_100(self):
        risk = self._make_risk()
        qty = risk.calc_position_size("7203", price=1000.0)
        self.assertEqual(qty % 100, 0)

    def test_jp_market_returns_multiple_of_100(self):
        """日本株（market='jp'）は単元株制度により 100 株単位に丸められる"""
        broker = _make_broker(balance=2_000_000.0)
        risk = RiskManager(broker, market="jp")
        risk.get_current_dd_ratio = MagicMock(return_value=0.0)
        qty = risk.calc_position_size("7203", price=1000.0)
        self.assertGreater(qty, 0)
        self.assertEqual(qty % 100, 0)

    def test_us_market_allows_single_share_lot(self):
        """米国株（market='us'）は 1 株単位で発注できる（100 株未満でも 0 にならない）"""
        broker = _make_broker(balance=2_000_000.0)
        risk = RiskManager(broker, market="us")
        risk.get_current_dd_ratio = MagicMock(return_value=0.0)
        # 高単価銘柄: 上限 balance×10%=200,000 円 / 30,000 円 ≒ 6 株。
        # lot=100 なら 0 株に丸められるが、lot=1 なら 1 株以上になる。
        qty = risk.calc_position_size("AAPL", price=30_000.0)
        self.assertGreater(qty, 0)
        self.assertLess(qty, 100)

    def test_unknown_market_falls_back_to_lot_100(self):
        """market 未指定・未知の市場は保守側の 100 株単位に丸める"""
        broker = _make_broker(balance=2_000_000.0)
        risk = RiskManager(broker, market="xx")
        risk.get_current_dd_ratio = MagicMock(return_value=0.0)
        qty = risk.calc_position_size("7203", price=1000.0)
        self.assertEqual(qty % 100, 0)

    def test_zero_price_returns_zero(self):
        risk = self._make_risk()
        qty = risk.calc_position_size("7203", price=0.0)
        self.assertEqual(qty, 0)

    def test_within_position_cap(self):
        balance = 1_000_000.0
        price = 500.0
        risk = self._make_risk(balance=balance)
        qty = risk.calc_position_size("7203", price=price)
        # 上限: balance × 10% / price
        self.assertLessEqual(qty * price, balance * MAX_POSITION_RATE + price)

    def test_high_win_rate_yields_more_than_low(self):
        risk = self._make_risk()
        qty_high = risk.calc_position_size(
            "7203", 1000.0, win_rate=0.7, avg_win=0.02, avg_loss=0.01
        )
        qty_low = risk.calc_position_size("7203", 1000.0, win_rate=0.4, avg_win=0.02, avg_loss=0.01)
        self.assertGreaterEqual(qty_high, qty_low)

    def test_lower_confidence_ratio_reduces_position_size(self):
        risk = self._make_risk()
        qty_high_conf = risk.calc_position_size("7203", 1000.0, confidence_ratio=1.0)
        qty_low_conf = risk.calc_position_size("7203", 1000.0, confidence_ratio=0.4)

        self.assertGreaterEqual(qty_high_conf, qty_low_conf)
        self.assertGreater(qty_high_conf, 0)


class TestRiskManagerPersistence(unittest.TestCase):
    """DB参照を伴う内部ヘルパーのテスト"""

    def test_daily_realized_loss_uses_paper_orders(self):
        broker = _make_broker()
        risk = RiskManager(broker)

        mock_con = MagicMock()
        mock_con.execute.return_value.fetchone.return_value = (-1234.0,)

        @contextmanager
        def mock_db():
            yield mock_con

        with patch("src.trading.risk_manager._db_connection", new=mock_db):
            daily_loss = risk._get_daily_realized_loss()

        self.assertEqual(daily_loss, 1234.0)
        query, params = mock_con.execute.call_args[0]
        self.assertIn("FROM paper_orders", query)
        self.assertEqual(params[:2], [int(OrderSide.SELL), int(OrderSide.SHORT_COVER)])

    def _window_start_param(self, now_utc: datetime, broker_name: str = "paper") -> object:
        broker = _make_broker()
        broker.broker_name = broker_name
        risk = RiskManager(broker)

        mock_con = MagicMock()
        mock_con.execute.return_value.fetchone.return_value = (1,)

        @contextmanager
        def mock_db():
            yield mock_con

        with (
            patch("src.trading.risk_manager._db_connection", new=mock_db),
            patch("src.trading.daily_loss_window._utc_now", return_value=now_utc),
        ):
            risk._get_daily_realized_loss()

        query, params = mock_con.execute.call_args[0]
        self.assertNotIn("CURRENT_DATE", query)
        return params[-1] if broker_name == "paper" else params[0]

    def test_daily_loss_on_monday_morning_counts_friday(self):
        # 月曜 2026-10-26 08:50 JST = 日曜 2026-10-25 23:50 UTC（#941）
        start = self._window_start_param(datetime(2026, 10, 25, 23, 50, tzinfo=timezone.utc))
        # 金曜 2026-10-23 00:00 JST = 2026-10-22 15:00 UTC から数える
        self.assertEqual(start, datetime(2026, 10, 22, 15, 0))

    def test_daily_loss_on_weekday_morning_counts_previous_day(self):
        # 水曜 2026-10-28 08:50 JST = 火曜 2026-10-27 23:50 UTC
        start = self._window_start_param(datetime(2026, 10, 27, 23, 50, tzinfo=timezone.utc))
        # 火曜 2026-10-27 00:00 JST = 2026-10-26 15:00 UTC から数える
        self.assertEqual(start, datetime(2026, 10, 26, 15, 0))

    def test_daily_loss_trade_pnl_on_monday_morning_counts_friday(self):
        start = self._window_start_param(
            datetime(2026, 10, 25, 23, 50, tzinfo=timezone.utc), broker_name="other"
        )
        self.assertEqual(start, datetime(2026, 10, 22, 15, 0))

    def test_daily_loss_after_holiday_monday_counts_friday(self):
        # 祝日（勤労感謝の日）の月曜の次の火曜 2026-11-24 08:50 JST = 2026-11-23 23:50 UTC（#1050）
        start = self._window_start_param(datetime(2026, 11, 23, 23, 50, tzinfo=timezone.utc))
        # 金曜 2026-11-20 00:00 JST = 2026-11-19 15:00 UTC から数える
        self.assertEqual(start, datetime(2026, 11, 19, 15, 0))

    def test_consecutive_losses_uses_paper_orders(self):
        broker = _make_broker()
        risk = RiskManager(broker)

        mock_con = MagicMock()
        mock_con.execute.return_value.fetchall.return_value = [(-100.0,), (-50.0,), (20.0,)]

        @contextmanager
        def mock_db():
            yield mock_con

        with patch("src.trading.risk_manager._db_connection", new=mock_db):
            consecutive = risk._get_consecutive_losses()

        self.assertEqual(consecutive, 2)
        query, params = mock_con.execute.call_args[0]
        self.assertIn("FROM paper_orders", query)
        self.assertEqual(params[:2], [int(OrderSide.SELL), int(OrderSide.SHORT_COVER)])
        self.assertIsInstance(params[2], datetime)
        self.assertEqual(params[3], MAX_CONSECUTIVE_LOSSES)

    def test_missing_trade_pnl_returns_none_for_non_paper_broker(self):
        """数える元が無いときは 0 でなく None（分からない）を返し、ゲートが止める側に倒す（#995）"""
        broker = _make_broker()
        broker.broker_name = "live"
        risk = RiskManager(broker)

        mock_con = MagicMock()
        mock_con.execute.return_value.fetchone.return_value = (0,)

        @contextmanager
        def mock_db():
            yield mock_con

        with patch("src.trading.risk_manager._db_connection", new=mock_db):
            daily_loss = risk._get_daily_realized_loss()

        self.assertIsNone(daily_loss)
        query, params = mock_con.execute.call_args[0]
        self.assertIn("information_schema.tables", query)
        self.assertEqual(params, ["trade_pnl"])


class _FakeClosedTradesCon:
    """決済の (realized_pnl, 時刻 naive UTC) を持ち、渡された時刻の下限と件数で絞って返す"""

    def __init__(self, trades: list[tuple[float, datetime]]) -> None:
        self._trades = trades

    def execute(self, query: str, params: list) -> MagicMock:
        result = MagicMock()
        if "information_schema.tables" in query:
            result.fetchone.return_value = (1,)
            return result
        starts = [p for p in params if isinstance(p, datetime)]
        limit = [p for p in params if isinstance(p, int) and not isinstance(p, bool)][-1]
        rows = [t for t in self._trades if not starts or t[1] >= starts[0]]
        rows.sort(key=lambda t: t[1], reverse=True)
        result.fetchall.return_value = [(pnl,) for pnl, _ in rows[:limit]]
        return result


class TestConsecutiveLossesTodayOnly(unittest.TestCase):
    """連続損失は日次損失と同じ区切り（daily_loss_window_start）からの決済だけを数える（#1311）"""

    # 水曜 2026-10-28 08:50 JST = 2026-10-27 23:50 UTC。区切りは 2026-10-26 15:00 UTC
    _NOW = datetime(2026, 10, 27, 23, 50, tzinfo=timezone.utc)

    def _gate(self, trades: list[tuple[float, datetime]], broker_name: str = "paper"):
        broker = _make_broker()
        broker.broker_name = broker_name
        risk = RiskManager(broker)
        risk._get_daily_realized_loss = MagicMock(return_value=0.0)
        con = _FakeClosedTradesCon(trades)

        @contextmanager
        def fake_db():
            yield con

        with (
            patch("src.trading.risk_manager._db_connection", new=fake_db),
            patch("src.trading.daily_loss_window._utc_now", return_value=self._NOW),
        ):
            return risk.evaluate_trading_gate()

    def test_losses_before_window_do_not_block(self):
        # 本番の 10-28 8:50 の形: 負けは 10-26 と 10-23 の決済で、区切りの後は0件
        trades = [
            (-21000.0, datetime(2026, 10, 26, 0, 25, 1)),
            (-9500.0, datetime(2026, 10, 26, 0, 25, 0)),
            (-3075.0, datetime(2026, 10, 23, 0, 5, 0)),
        ]
        for broker_name in ("paper", "other"):
            with self.subTest(broker=broker_name):
                status = self._gate(trades, broker_name)
                self.assertTrue(status.is_allowed)
                self.assertEqual(status.consecutive_losses, 0)

    def test_three_losses_in_window_block(self):
        trades = [
            (-100.0, datetime(2026, 10, 27, 0, 5, 0)),
            (-200.0, datetime(2026, 10, 27, 1, 0, 0)),
            (-300.0, datetime(2026, 10, 27, 5, 0, 0)),
        ]
        for broker_name in ("paper", "other"):
            with self.subTest(broker=broker_name):
                status = self._gate(trades, broker_name)
                self.assertFalse(status.is_allowed)
                self.assertEqual(status.reason_code, "consecutive_losses")
                self.assertEqual(status.consecutive_losses, MAX_CONSECUTIVE_LOSSES)

    def test_win_breaks_streak_in_window(self):
        # 古い順に 負け・負け・勝ち・負け → 直近から数えて連続1回
        trades = [
            (-100.0, datetime(2026, 10, 27, 0, 5, 0)),
            (-200.0, datetime(2026, 10, 27, 1, 0, 0)),
            (50.0, datetime(2026, 10, 27, 2, 0, 0)),
            (-300.0, datetime(2026, 10, 27, 5, 0, 0)),
        ]
        for broker_name in ("paper", "other"):
            with self.subTest(broker=broker_name):
                status = self._gate(trades, broker_name)
                self.assertTrue(status.is_allowed)
                self.assertEqual(status.consecutive_losses, 1)


# ---------------------------------------------------------------------------
# R-216: RiskManager optimal_params.json 自動ロード
# ---------------------------------------------------------------------------


class TestRiskManagerOptimalParamsAutoLoad(unittest.TestCase):
    """RiskManager.__init__ が optimal_params.json を自動ロードするテスト"""

    _MOCK_TARGET = "src.trading.risk_manager.get_optimal_params"

    def test_stop_loss_and_take_profit_loaded_from_json(self):
        """market/symbol を指定すると JSON の stop_loss_pct/take_profit_pct が設定される"""
        params = {"threshold": 0.01, "stop_loss_pct": 0.03, "take_profit_pct": 0.07}
        with patch(self._MOCK_TARGET, return_value=params) as mock_fn:
            risk = RiskManager(_make_broker(), market="jp", symbol="7203")
        mock_fn.assert_called_once_with("jp", "7203")
        self.assertAlmostEqual(risk.stop_loss_pct, 0.03)
        self.assertAlmostEqual(risk.take_profit_pct, 0.07)

    def test_stop_loss_falls_back_to_default_when_json_not_found(self):
        """JSON に無い銘柄は既定の損切りの線（DEFAULT_STOP_LOSS_PCT）を使い、warning を出す（#880）"""
        with (
            patch(self._MOCK_TARGET, return_value=None),
            patch("src.trading.risk_manager.DEFAULT_STOP_LOSS_PCT", 0.08),
            self.assertLogs("src.trading.risk_manager", level="WARNING") as logs,
        ):
            risk = RiskManager(_make_broker(), market="jp", symbol="9999")
        self.assertAlmostEqual(risk.stop_loss_pct, 0.08)
        self.assertIsNone(risk.take_profit_pct)
        self.assertTrue(any("0.08" in m for m in logs.output))

    def test_stop_loss_falls_back_to_default_when_null_in_json(self):
        """JSON の値が null なら既定の損切りの線を使い、warning を出す。利確は null のまま（#880）"""
        params = {"threshold": 0.005, "stop_loss_pct": None, "take_profit_pct": None}
        with (
            patch(self._MOCK_TARGET, return_value=params),
            patch("src.trading.risk_manager.DEFAULT_STOP_LOSS_PCT", 0.08),
            self.assertLogs("src.trading.risk_manager", level="WARNING") as logs,
        ):
            risk = RiskManager(_make_broker(), market="us", symbol="AAPL")
        self.assertAlmostEqual(risk.stop_loss_pct, 0.08)
        self.assertIsNone(risk.take_profit_pct)
        self.assertTrue(any("AAPL" in m for m in logs.output))
        self.assertEqual(risk.check_sl_tp(100.0, 92.0)[0], True)
        self.assertEqual(risk.check_sl_tp(100.0, 92.5)[0], False)

    def test_default_stop_loss_zero_disables_fallback(self):
        """DEFAULT_STOP_LOSS_PCT=0 なら既定の線を使わない（今までどおり損切り無し）"""
        params = {"stop_loss_pct": None, "take_profit_pct": None}
        with (
            patch(self._MOCK_TARGET, return_value=params),
            patch("src.trading.risk_manager.DEFAULT_STOP_LOSS_PCT", 0.0),
        ):
            risk = RiskManager(_make_broker(), market="jp", symbol="7203")
        self.assertIsNone(risk.stop_loss_pct)

    def test_json_stop_loss_wins_over_default(self):
        """JSON に数の値があれば、既定の線より JSON を使う"""
        params = {"stop_loss_pct": 0.03, "take_profit_pct": None}
        with (
            patch(self._MOCK_TARGET, return_value=params),
            patch("src.trading.risk_manager.DEFAULT_STOP_LOSS_PCT", 0.08),
        ):
            risk = RiskManager(_make_broker(), market="jp", symbol="7203")
        self.assertAlmostEqual(risk.stop_loss_pct, 0.03)

    def test_nan_stop_loss_falls_back_to_default(self):
        """JSON の stop_loss_pct が NaN なら null と同じく既定の線を使い、SL が発動する（#1241）"""
        params = {"stop_loss_pct": float("nan"), "take_profit_pct": float("nan")}
        with (
            patch(self._MOCK_TARGET, return_value=params),
            patch("src.trading.risk_manager.DEFAULT_STOP_LOSS_PCT", 0.08),
            self.assertLogs("src.trading", level="WARNING") as logs,
        ):
            risk = RiskManager(_make_broker(), market="jp", symbol="7203")
        self.assertAlmostEqual(risk.stop_loss_pct, 0.08)
        self.assertIsNone(risk.take_profit_pct)
        self.assertTrue(any("stop_loss_pct=nan" in m for m in logs.output))
        self.assertTrue(any("DEFAULT_STOP_LOSS_PCT=0.08" in m for m in logs.output))
        self.assertEqual(risk.check_sl_tp(100.0, 92.0)[0], True)
        self.assertEqual(risk.check_sl_tp(100.0, 92.5)[0], False)

    def test_non_positive_or_infinite_sl_tp_are_treated_as_none(self):
        """無限・0・負の stop_loss_pct と take_profit_pct は None とみなす（#1241）"""
        for bad in (float("inf"), float("-inf"), 0.0, -0.03):
            with self.subTest(bad=bad):
                params = {"stop_loss_pct": bad, "take_profit_pct": bad}
                with (
                    patch(self._MOCK_TARGET, return_value=params),
                    patch("src.trading.risk_manager.DEFAULT_STOP_LOSS_PCT", 0.08),
                ):
                    risk = RiskManager(_make_broker(), market="jp", symbol="7203")
                self.assertAlmostEqual(risk.stop_loss_pct, 0.08)
                self.assertIsNone(risk.take_profit_pct)

    def test_no_json_load_when_market_symbol_not_given(self):
        """market/symbol を指定しない場合は get_optimal_params が呼ばれない"""
        with patch(self._MOCK_TARGET) as mock_fn:
            risk = RiskManager(_make_broker())
        mock_fn.assert_not_called()
        self.assertIsNone(risk.stop_loss_pct)
        self.assertIsNone(risk.take_profit_pct)

    def test_no_json_load_when_only_symbol_given(self):
        """symbol のみ指定（market なし）の場合は get_optimal_params が呼ばれない"""
        with patch(self._MOCK_TARGET) as mock_fn:
            risk = RiskManager(_make_broker(), symbol="7203")
        mock_fn.assert_not_called()
        self.assertIsNone(risk.stop_loss_pct)
        self.assertIsNone(risk.take_profit_pct)

    def test_existing_gate_check_unaffected_by_market_symbol(self):
        """market/symbol を渡してもゲートチェックの動作が変わらない"""
        broker = _make_broker()
        params = {"stop_loss_pct": 0.03, "take_profit_pct": 0.07}
        with patch(self._MOCK_TARGET, return_value=params):
            risk = RiskManager(broker, market="jp", symbol="7203")
        risk._get_daily_realized_loss = MagicMock(return_value=0.0)
        risk._get_consecutive_losses = MagicMock(return_value=0)
        self.assertTrue(risk.is_trading_allowed())


# ---------------------------------------------------------------------------
# R-217: RiskManager BT実績Kelly値フィードバック
# ---------------------------------------------------------------------------


class TestRiskManagerKellyBtFeedback(unittest.TestCase):
    """RiskManager がBT実績Kelly値をロード・参照するテスト"""

    _MOCK_TARGET = "src.trading.risk_manager.get_optimal_params"

    def test_kelly_params_loaded_from_metrics(self):
        """metrics に win_rate/avg_win/avg_loss があればインスタンス属性にセットされる"""
        params = {
            "stop_loss_pct": None,
            "take_profit_pct": None,
            "metrics": {
                "win_rate": 0.62,
                "avg_win": 0.021,
                "avg_loss": 0.011,
            },
        }
        with patch(self._MOCK_TARGET, return_value=params):
            risk = RiskManager(_make_broker(), market="jp", symbol="7203")

        self.assertAlmostEqual(risk.kelly_win_rate, 0.62)
        self.assertAlmostEqual(risk.kelly_avg_win, 0.021)
        self.assertAlmostEqual(risk.kelly_avg_loss, 0.011)

    def test_kelly_params_fallback_when_json_not_found(self):
        """JSON が存在しない（None）場合はデフォルト値が使われる"""
        from config.trading_policy import DEFAULT_AVG_LOSS, DEFAULT_AVG_WIN, DEFAULT_WIN_RATE

        with patch(self._MOCK_TARGET, return_value=None):
            risk = RiskManager(_make_broker(), market="jp", symbol="9999")

        self.assertAlmostEqual(risk.kelly_win_rate, DEFAULT_WIN_RATE)
        self.assertAlmostEqual(risk.kelly_avg_win, DEFAULT_AVG_WIN)
        self.assertAlmostEqual(risk.kelly_avg_loss, DEFAULT_AVG_LOSS)

    def test_kelly_params_fallback_when_no_market_symbol(self):
        """market/symbol 未指定の場合もデフォルト値が使われる"""
        from config.trading_policy import DEFAULT_AVG_LOSS, DEFAULT_AVG_WIN, DEFAULT_WIN_RATE

        with patch(self._MOCK_TARGET) as mock_fn:
            risk = RiskManager(_make_broker())

        mock_fn.assert_not_called()
        self.assertAlmostEqual(risk.kelly_win_rate, DEFAULT_WIN_RATE)
        self.assertAlmostEqual(risk.kelly_avg_win, DEFAULT_AVG_WIN)
        self.assertAlmostEqual(risk.kelly_avg_loss, DEFAULT_AVG_LOSS)

    def test_explicit_args_override_instance_attributes(self):
        """calc_position_size に明示的に引数を渡すとインスタンス属性より優先される"""
        params = {
            "stop_loss_pct": None,
            "take_profit_pct": None,
            "metrics": {"win_rate": 0.62, "avg_win": 0.021, "avg_loss": 0.011},
        }
        with patch(self._MOCK_TARGET, return_value=params):
            risk = RiskManager(_make_broker(balance=1_000_000.0), market="jp", symbol="7203")
        risk.get_current_dd_ratio = MagicMock(return_value=0.0)

        risk.get_current_dd_ratio = MagicMock(return_value=0.0)

        # 明示的に低い勝率を指定 → インスタンス属性の 0.62 より少ない株数になるはず
        # VIX が分からないと縮小で 100 株未満に丸まるため、閾値未満の値を与える（#1508）
        with patch("src.trading.risk_manager.fetch_latest_vix", return_value=15.0):
            qty_explicit = risk.calc_position_size(
                "7203", 1000.0, win_rate=0.4, avg_win=0.01, avg_loss=0.01
            )
            qty_instance = risk.calc_position_size("7203", 1000.0)

        self.assertGreater(qty_instance, qty_explicit)

    def test_avg_win_fallback_when_key_missing_in_old_format(self):
        """旧形式（avg_win/avg_loss キー不在）でもデフォルト値にフォールバックする"""
        from config.trading_policy import DEFAULT_AVG_LOSS, DEFAULT_AVG_WIN

        params = {
            "stop_loss_pct": None,
            "take_profit_pct": None,
            "metrics": {
                "win_rate": 0.58,
                # avg_win / avg_loss キーなし（旧形式）
            },
        }
        with patch(self._MOCK_TARGET, return_value=params):
            risk = RiskManager(_make_broker(), market="jp", symbol="7203")

        self.assertAlmostEqual(risk.kelly_win_rate, 0.58)
        self.assertAlmostEqual(risk.kelly_avg_win, DEFAULT_AVG_WIN)
        self.assertAlmostEqual(risk.kelly_avg_loss, DEFAULT_AVG_LOSS)

    def test_none_args_use_instance_kelly_attributes(self):
        """win_rate=None のとき self.kelly_win_rate が使われる（結果確認）"""
        params = {
            "stop_loss_pct": None,
            "take_profit_pct": None,
            "metrics": {"win_rate": 0.70, "avg_win": 0.025, "avg_loss": 0.010},
        }
        with patch(self._MOCK_TARGET, return_value=params):
            risk = RiskManager(_make_broker(balance=1_000_000.0), market="jp", symbol="7203")

        # None を明示 → インスタンス属性 (0.70) を使用
        qty_none = risk.calc_position_size("7203", 1000.0, win_rate=None)
        # 直接値を渡す（同値）
        qty_direct = risk.calc_position_size(
            "7203", 1000.0, win_rate=0.70, avg_win=0.025, avg_loss=0.010
        )

        self.assertEqual(qty_none, qty_direct)


# ---------------------------------------------------------------------------
# R-406: VIX テールリスクヘッジ
# ---------------------------------------------------------------------------


class TestComputeVixPositionScale(unittest.TestCase):
    """compute_vix_position_scale() の単体テスト"""

    def test_none_vix_returns_scale(self):
        """VIX が分からない（None）ときは急騰と同じく縮小する（#1508）。

        取れない日や古い値しか無い日に満額で建てないよう、縮小なしの 1.0 から改めた。
        """
        from config.trading_policy import VIX_POSITION_SCALE
        from src.trading.risk_manager import compute_vix_position_scale

        self.assertAlmostEqual(compute_vix_position_scale(None), VIX_POSITION_SCALE)

    def test_vix_below_threshold_returns_one(self):
        from src.trading.risk_manager import compute_vix_position_scale

        self.assertAlmostEqual(compute_vix_position_scale(20.0), 1.0)

    def test_vix_at_threshold_returns_scale(self):
        from config.trading_policy import VIX_POSITION_SCALE, VIX_SPIKE_THRESHOLD
        from src.trading.risk_manager import compute_vix_position_scale

        scale = compute_vix_position_scale(VIX_SPIKE_THRESHOLD)
        self.assertAlmostEqual(scale, VIX_POSITION_SCALE)

    def test_vix_above_threshold_returns_scale(self):
        from config.trading_policy import VIX_POSITION_SCALE
        from src.trading.risk_manager import compute_vix_position_scale

        scale = compute_vix_position_scale(50.0)
        self.assertAlmostEqual(scale, VIX_POSITION_SCALE)
        self.assertLess(scale, 1.0)


class TestFetchLatestVix(unittest.TestCase):
    """fetch_latest_vix() の DB アクセステスト"""

    def test_returns_float_when_data_exists(self):
        from contextlib import contextmanager
        from datetime import date

        from src.trading.risk_manager import fetch_latest_vix

        mock_con = MagicMock()
        # 古い日付だと分からない扱いで None になるため、今日の日付にする（#1508）
        mock_con.execute.return_value.fetchone.return_value = (28.5, date.today())

        @contextmanager
        def mock_db():
            yield mock_con

        with patch("src.trading.vix_fetch._db_connection", new=mock_db):
            vix = fetch_latest_vix()

        self.assertAlmostEqual(vix, 28.5)

    def test_returns_none_when_no_data(self):
        from contextlib import contextmanager

        from src.trading.risk_manager import fetch_latest_vix

        mock_con = MagicMock()
        mock_con.execute.return_value.fetchone.return_value = None

        @contextmanager
        def mock_db():
            yield mock_con

        with patch("src.trading.vix_fetch._db_connection", new=mock_db):
            vix = fetch_latest_vix()

        self.assertIsNone(vix)

    def test_returns_none_on_db_error(self):
        from contextlib import contextmanager

        from src.trading.risk_manager import fetch_latest_vix

        @contextmanager
        def mock_db_error():
            raise RuntimeError("DB接続失敗")
            yield  # noqa: unreachable

        with patch("src.trading.vix_fetch._db_connection", new=mock_db_error):
            vix = fetch_latest_vix()

        self.assertIsNone(vix)

    def test_queries_vix_close_lag1_not_raw_vix_close(self):
        """回帰テスト（#697）: stock_features には生の vix_close 列は保存されず
        vix_close_lag1 のみが存在する。最新の終値が取れず lag1 に戻る道（#823）で
        誤って存在しない vix_close 列を参照すると本番で UndefinedColumn エラーになるため、
        実行される SQL が vix_close_lag1 を参照していることを固定する。
        """
        from contextlib import contextmanager

        from src.trading.risk_manager import fetch_latest_vix

        mock_con = MagicMock()
        mock_con.execute.return_value.fetchone.return_value = (28.5, "2026-10-22")

        @contextmanager
        def mock_db():
            yield mock_con

        with patch("src.trading.vix_fetch._db_connection", new=mock_db):
            fetch_latest_vix()

        executed_sql = mock_con.execute.call_args[0][0]
        self.assertIn("vix_close_lag1", executed_sql)
        self.assertNotIn("SELECT vix_close\n", executed_sql)
        # row_num は symbol ごとに採番され銘柄横断で比較不能なため date でソートする
        self.assertIn("ORDER BY date DESC", executed_sql)


def _vix_history(values, end):
    """yf.Ticker("^VIX").history() の戻り値の形（日付の index と Close 列）を作る。"""
    import pandas as pd

    idx = pd.bdate_range(end=end, periods=len(values))
    return pd.DataFrame({"Close": values}, index=idx)


class TestFetchLatestVixUsesLatestClose(unittest.TestCase):
    """Issue #823: 発注の時点で分かっている最新の VIX の終値（T）で判定する。"""

    _KELLY = dict(win_rate=0.6, avg_win=0.02, avg_loss=0.01)

    def _lag1_db(self, value, day):
        mock_con = MagicMock()
        mock_con.execute.return_value.fetchone.return_value = (value, day)

        @contextmanager
        def mock_db():
            yield mock_con

        return mock_db

    def _make_risk(self):
        risk = RiskManager(_make_broker(balance=10_000_000.0))
        risk.get_current_dd_ratio = MagicMock(return_value=0.0)
        risk._market = "us"
        return risk

    def test_spike_on_latest_day_scales_position(self):
        """T-1 は閾値未満・T は閾値以上のとき、calc_position_size が縮小を掛ける。"""
        from datetime import date, timedelta

        from src.trading.risk_manager import VIX_POSITION_SCALE

        today = date.today()
        hist = _vix_history([20.0, 35.0], end=today)
        ticker = MagicMock()
        ticker.history.return_value = hist

        base_risk = self._make_risk()
        with patch("src.trading.risk_manager.fetch_latest_vix", return_value=15.0):
            qty_base = base_risk.calc_position_size("AAPL", price=100.0, **self._KELLY)

        risk = self._make_risk()
        with (
            patch("yfinance.Ticker", return_value=ticker),
            patch(
                "src.trading.vix_fetch._db_connection",
                new=self._lag1_db(20.0, today - timedelta(days=1)),
            ),
        ):
            qty = risk.calc_position_size("AAPL", price=100.0, **self._KELLY)

        self.assertGreater(qty_base, 0)
        self.assertEqual(qty, int(qty_base * VIX_POSITION_SCALE))

    def test_falls_back_to_lag1_with_warning_when_raw_unavailable(self):
        """生の値が取れないときは lag1 に戻し、WARNING を出し、発注は止まらない。"""
        from datetime import date

        risk = self._make_risk()
        with (
            patch("yfinance.Ticker", side_effect=RuntimeError("network down")),
            patch(
                "src.trading.vix_fetch._db_connection",
                new=self._lag1_db(35.0, date.today()),
            ),
            self.assertLogs("src.trading.risk_manager", level="WARNING") as logs,
        ):
            from src.trading.risk_manager import fetch_latest_vix

            vix = fetch_latest_vix()
            qty = risk.calc_position_size("AAPL", price=100.0)

        self.assertAlmostEqual(vix, 35.0)
        self.assertGreaterEqual(qty, 0)
        self.assertTrue(any("lag1" in m for m in logs.output))

    def test_stale_latest_close_warns(self):
        """返す値の日付が5営業日より前なら WARNING を出し、分からない（None）とする（#1508）。"""
        from datetime import date, timedelta

        from src.trading.risk_manager import fetch_latest_vix

        ticker = MagicMock()
        ticker.history.return_value = _vix_history([25.0], end=date.today() - timedelta(days=14))
        with (
            patch("yfinance.Ticker", return_value=ticker),
            self.assertLogs("src.trading.risk_manager", level="WARNING") as logs,
        ):
            vix = fetch_latest_vix()

        self.assertIsNone(vix)
        self.assertTrue(any("古" in m for m in logs.output))

    def _qty_with_vix(self, value):
        risk = self._make_risk()
        with patch("src.trading.risk_manager.fetch_latest_vix", return_value=value):
            return risk.calc_position_size("AAPL", price=100.0, **self._KELLY)

    def test_unknown_vix_scales_position(self):
        """fetch_latest_vix が None のとき、縮小を掛けた株数を返す（#1508）。"""
        from src.trading.risk_manager import VIX_POSITION_SCALE

        qty_calm = self._qty_with_vix(15.0)
        qty_unknown = self._qty_with_vix(None)

        self.assertGreater(qty_calm, 0)
        self.assertEqual(qty_unknown, int(qty_calm * VIX_POSITION_SCALE))

    def test_stale_vix_below_threshold_scales_position(self):
        """値が古いときは閾値未満でも縮小を掛け、日付つきの WARNING を出す（#1508）。"""
        from datetime import date, timedelta

        from src.trading.risk_manager import VIX_POSITION_SCALE

        qty_calm = self._qty_with_vix(15.0)
        stale_day = date.today() - timedelta(days=14)
        ticker = MagicMock()
        ticker.history.return_value = _vix_history([15.0], end=stale_day)
        risk = self._make_risk()
        with (
            patch("yfinance.Ticker", return_value=ticker),
            self.assertLogs("src.trading.risk_manager", level="WARNING") as logs,
        ):
            qty = risk.calc_position_size("AAPL", price=100.0, **self._KELLY)

        self.assertGreater(qty_calm, 0)
        self.assertEqual(qty, int(qty_calm * VIX_POSITION_SCALE))
        as_of = str(_vix_history([15.0], end=stale_day).index[-1].date())
        self.assertTrue(any("古" in m and as_of in m for m in logs.output))

    def test_fresh_vix_below_threshold_does_not_scale(self):
        """取れた新しい値が閾値未満なら、今までどおり縮小しない。"""
        from datetime import date

        qty_calm = self._qty_with_vix(15.0)
        ticker = MagicMock()
        ticker.history.return_value = _vix_history([15.0], end=date.today())
        risk = self._make_risk()
        with patch("yfinance.Ticker", return_value=ticker):
            qty = risk.calc_position_size("AAPL", price=100.0, **self._KELLY)

        self.assertGreater(qty, 0)
        self.assertEqual(qty, qty_calm)

    def test_unavailable_vix_warns(self):
        """^VIX も lag1 も取れないときは、取れなかったことを WARNING に出す（#1508）。"""
        from src.trading.risk_manager import fetch_latest_vix

        with (
            patch("yfinance.Ticker", side_effect=RuntimeError("network down")),
            patch("src.trading.vix_fetch._db_connection", new=self._lag1_db_none()),
            self.assertLogs("src.trading.risk_manager", level="WARNING") as logs,
        ):
            vix = fetch_latest_vix()

        self.assertIsNone(vix)
        self.assertTrue(any("取れない" in m and "縮小" in m for m in logs.output))

    def _lag1_db_none(self):
        mock_con = MagicMock()
        mock_con.execute.return_value.fetchone.return_value = None

        @contextmanager
        def mock_db():
            yield mock_con

        return mock_db

    def test_threshold_and_scale_values_unchanged(self):
        from src.trading.risk_manager import VIX_POSITION_SCALE, VIX_SPIKE_THRESHOLD

        self.assertEqual(VIX_SPIKE_THRESHOLD, 30.0)
        self.assertEqual(VIX_POSITION_SCALE, 0.5)


class TestCalcPositionSizeVixScale(unittest.TestCase):
    """calc_position_size() が VIX スケールを適用するテスト"""

    def _make_risk(self, balance=1_000_000.0):
        broker = _make_broker(balance=balance)
        risk = RiskManager(broker)
        return risk

    @staticmethod
    def _fake_db(row):
        con = MagicMock()
        con.execute.return_value.fetchone.return_value = row

        @contextmanager
        def fake_db():
            yield con

        return fake_db

    def _qty_with_db_vix(self, vix_value, vix_target="src.trading.vix_fetch._db_connection"):
        """偽の DB の vix_close_lag1 を fetch_latest_vix に読ませて株数を出す（#1860）。

        ^VIX は取れない形にして lag1 の道を通し、DD の読みは peak 無し（DD 0）にする。
        VIX は1回の発注（インスタンス）の中で使い回すため、毎回作り直す（#1046）。
        """
        from datetime import date

        vix_db = self._fake_db((vix_value, date.today()))
        unread_db = self._fake_db(None)
        with (
            patch("yfinance.Ticker", side_effect=RuntimeError("network down")),
            patch("src.trading.vix_fetch._db_connection", new=unread_db),
            patch("src.trading.risk_manager._db_connection", new=self._fake_db(None)),
            patch(vix_target, new=vix_db),
        ):
            return self._make_risk().calc_position_size("AAPL", price=100.0)

    def test_vix_on_risk_manager_db_is_not_read(self):
        """VIX を risk_manager の DB に置いても読まれず、高低で株数が変わらない（#1860）。

        上のテストが vix_fetch の DB の VIX を読んで縮むことの裏づけ。
        """
        target = "src.trading.risk_manager._db_connection"
        qty_normal = self._qty_with_db_vix(15.0, vix_target=target)
        qty_spike = self._qty_with_db_vix(50.0, vix_target=target)

        self.assertEqual(qty_spike, qty_normal)

    def test_high_vix_reduces_position_size(self):
        from src.trading.risk_manager import VIX_POSITION_SCALE

        qty_normal = self._qty_with_db_vix(15.0)
        qty_spike = self._qty_with_db_vix(50.0)

        # VIX が分からないときの縮小なら両方が同じく縮み、ここで落ちる
        self.assertGreater(qty_normal, 0)
        self.assertLess(qty_spike, qty_normal)
        self.assertEqual(qty_spike, int(qty_normal * VIX_POSITION_SCALE))


# ---------------------------------------------------------------------------
# レジーム別 Kelly 乗数 (Issue #397)
# ---------------------------------------------------------------------------


class TestCalcPositionSizeRegime(unittest.TestCase):
    """calc_position_size() の market_regime 引数テスト"""

    # kelly * HALF_KELLY = 0.175 * 0.375 = 0.0656 < MAX_POSITION_RATE(0.1) → キャップ不発
    _WIN_RATE = 0.55
    _AVG_WIN = 0.012
    _AVG_LOSS = 0.010
    _BALANCE = 10_000_000.0
    _PRICE = 10.0

    def _make_risk(self):
        broker = _make_broker(balance=self._BALANCE)
        risk = RiskManager(broker)
        risk.get_current_dd_ratio = MagicMock(return_value=0.0)
        return risk

    def _qty(self, regime):
        risk = self._make_risk()
        return risk.calc_position_size(
            "7203",
            price=self._PRICE,
            win_rate=self._WIN_RATE,
            avg_win=self._AVG_WIN,
            avg_loss=self._AVG_LOSS,
            market_regime=regime,
        )

    def test_bull_regime_same_as_none(self):
        """market_regime="bull" は乗数=1.0 なので market_regime=None と同じ株数"""
        self.assertEqual(self._qty("bull"), self._qty(None))

    def test_bear_regime_halves_position(self):
        """market_regime="bear" は乗数=0.5 で約半分の株数"""
        qty_none = self._qty(None)
        qty_bear = self._qty("bear")
        self.assertGreater(qty_none, 0)
        self.assertLess(qty_bear, qty_none)
        self.assertAlmostEqual(qty_bear / qty_none, 0.5, delta=0.1)

    def test_range_regime_reduces_position(self):
        """market_regime="range" は乗数=0.7 で約 70% の株数"""
        qty_none = self._qty(None)
        qty_range = self._qty("range")
        self.assertGreater(qty_none, 0)
        self.assertLess(qty_range, qty_none)
        self.assertAlmostEqual(qty_range / qty_none, 0.7, delta=0.1)

    def test_unknown_regime_does_not_raise_and_defaults_to_one(self):
        """未知レジームは例外を出さず乗数=1.0 として動作する"""
        self.assertEqual(self._qty("unknown"), self._qty(None))


class TestTotalEquityBasedDrawdown(unittest.TestCase):
    """DD 判定が現金残高ではなく総資産を基準にすることのテスト（#696）"""

    def _positions(self):
        return [
            {"symbol": "7203", "qty": 100, "avg_price": 2_000.0, "current_price": 2_500.0},
            {"symbol": "6758", "qty": 50, "avg_price": 1_000.0, "current_price": 900.0},
        ]

    def test_total_equity_includes_position_market_value(self):
        broker = _make_broker(balance=500_000.0, positions=self._positions())
        risk = RiskManager(broker)
        # 現金 500,000 + (100×2,500) + (50×900) = 795,000
        self.assertAlmostEqual(risk.get_total_equity(), 795_000.0)

    def test_total_equity_not_nan_when_position_unpriced(self):
        """現在値が NaN の保有が混ざっても総資産は NaN にならない（#844）。
        評価できない保有は時価0として数え（止める側）、WARNING を出す"""
        positions = self._positions() + [
            {"symbol": "9984", "qty": 10, "avg_price": 5_000.0, "current_price": float("nan")}
        ]
        broker = _make_broker(balance=500_000.0, positions=positions)
        risk = RiskManager(broker)
        with self.assertLogs("src.trading.risk_manager", level="WARNING"):
            equity = risk.get_total_equity()
        self.assertAlmostEqual(equity, 795_000.0)

    def test_dd_ratio_counts_unpriced_position_as_loss(self):
        """評価できない保有のある日も DD のゲートが外れない（NaN で 0.0 にならない）"""
        positions = [
            {"symbol": "9984", "qty": 100, "avg_price": 1_000.0, "current_price": float("nan")}
        ]
        broker = _make_broker(balance=900_000.0, positions=positions)
        risk = RiskManager(broker)

        mock_con = MagicMock()
        mock_con.execute.return_value.fetchone.return_value = (1_000_000.0,)

        @contextmanager
        def mock_db():
            yield mock_con

        with patch("src.trading.risk_manager._db_connection", new=mock_db):
            dd = risk.get_current_dd_ratio()

        self.assertAlmostEqual(dd, 0.1)

    def test_total_equity_includes_short_unrealized_loss(self):
        """空売りの含み損が総資産から引かれる（#1148）"""
        broker = _make_broker(balance=500_000.0, positions=self._positions())
        broker.get_short_positions.return_value = [
            {
                "symbol": "9984",
                "qty": 100,
                "avg_short_price": 1_000.0,
                "current_price": 1_200.0,
                "unrealized_pnl": -20_000.0,
            }
        ]
        risk = RiskManager(broker)
        # 795,000（現金＋買い持ちの時価）- 20,000（空売りの含み損）
        self.assertAlmostEqual(risk.get_total_equity(), 775_000.0)

    def test_total_equity_skips_unpriced_short(self):
        """評価できない空売りは NaN にせず数えず、WARNING を出す（#844 と同じ扱い）"""
        broker = _make_broker(balance=500_000.0, positions=self._positions())
        broker.get_short_positions.return_value = [
            {
                "symbol": "9984",
                "qty": 100,
                "avg_short_price": 1_000.0,
                "current_price": float("nan"),
                "unrealized_pnl": float("nan"),
            }
        ]
        risk = RiskManager(broker)
        with self.assertLogs("src.trading.risk_manager", level="WARNING"):
            equity = risk.get_total_equity()
        self.assertAlmostEqual(equity, 795_000.0)

    def test_total_equity_raises_when_short_positions_unreadable(self):
        """空売りが読めない broker では空売り抜きの総資産を返さず例外を出す（#1458）"""
        broker = MagicMock(spec=["get_balance", "get_positions", "broker_name"])
        broker.get_balance.return_value = 500_000.0
        broker.get_positions.return_value = self._positions()
        risk = RiskManager(broker)
        with self.assertRaises(AttributeError):
            risk.get_total_equity()

    def test_total_equity_is_cached_across_calls(self):
        """発注ループ中に銘柄ごとへ再取得しないこと（ポジション時価取得は高コスト）"""
        broker = _make_broker(balance=500_000.0, positions=self._positions())
        risk = RiskManager(broker)
        risk.get_total_equity()
        risk.get_total_equity()
        self.assertEqual(broker.get_positions.call_count, 1)

    def test_dd_ratio_zero_when_cash_dropped_but_equity_intact(self):
        """現金が減っても株に変わっているだけならドローダウンは 0% になる（#696 の本質）"""
        from contextlib import contextmanager

        broker = _make_broker(balance=100_000.0, positions=self._positions())
        risk = RiskManager(broker)

        mock_con = MagicMock()
        # peak_balance は総資産と同額（100,000 + 250,000 + 45,000 = 395,000）
        mock_con.execute.return_value.fetchone.return_value = (395_000.0,)

        @contextmanager
        def mock_db():
            yield mock_con

        with patch("src.trading.risk_manager._db_connection", new=mock_db):
            dd = risk.get_current_dd_ratio()

        # 現金だけ見れば (395,000-100,000)/395,000 = 74.7% の偽DDになるところ
        self.assertAlmostEqual(dd, 0.0)

    def test_dd_ratio_reflects_real_loss_on_equity(self):
        """総資産が実際に目減りした場合はドローダウンとして検出される"""
        from contextlib import contextmanager

        broker = _make_broker(balance=100_000.0, positions=self._positions())
        risk = RiskManager(broker)

        mock_con = MagicMock()
        mock_con.execute.return_value.fetchone.return_value = (1_000_000.0,)

        @contextmanager
        def mock_db():
            yield mock_con

        with patch("src.trading.risk_manager._db_connection", new=mock_db):
            dd = risk.get_current_dd_ratio()

        # 総資産 = 100,000 + 250,000 + 45,000 = 395,000 → (1,000,000-395,000)/1,000,000
        self.assertAlmostEqual(dd, 0.605)

    def test_update_peak_balance_uses_total_equity(self):
        """peak_balance の更新も総資産基準で行われる"""
        from contextlib import contextmanager

        broker = _make_broker(balance=500_000.0, positions=self._positions())
        risk = RiskManager(broker)

        mock_con = MagicMock()
        mock_con.execute.return_value.fetchone.return_value = (700_000.0,)

        @contextmanager
        def mock_db():
            yield mock_con

        with patch("src.trading.risk_manager._db_connection", new=mock_db):
            risk.update_peak_balance()

        update_calls = [
            c for c in mock_con.execute.call_args_list if "UPDATE dd_state" in str(c[0][0])
        ]
        self.assertEqual(len(update_calls), 1)
        # 総資産 795,000 > peak 700,000 なので更新される
        self.assertAlmostEqual(update_calls[0][0][1][0], 795_000.0)


class _FakeDdStateCon:
    """broker_name ごとの dd_state を辞書で持つ偽の接続（#1787）"""

    def __init__(self, rows: dict[str, float] | None = None) -> None:
        self.rows: dict[str, float] = dict(rows or {})
        self._last: tuple | None = None

    def execute(self, sql: str, params: list | None = None) -> "_FakeDdStateCon":
        params = params or []
        if sql.lstrip().startswith("SELECT"):
            (broker_name,) = params
            peak = self.rows.get(broker_name)
            self._last = None if peak is None else (peak,)
        elif sql.lstrip().startswith("INSERT"):
            broker_name, peak = params
            self.rows.setdefault(broker_name, peak)
        elif sql.lstrip().startswith("UPDATE"):
            peak, broker_name = params
            self.rows[broker_name] = peak
        return self

    def fetchone(self) -> tuple | None:
        return self._last


class TestDdStatePerBroker(unittest.TestCase):
    """DD の基準を Broker ごとに分けて持つ（#1787）"""

    def _risk(self, broker_name: str, balance: float) -> RiskManager:
        broker = _make_broker(balance=balance)
        broker.broker_name = broker_name
        broker.get_short_positions.return_value = []
        return RiskManager(broker)

    def _db(self, con: _FakeDdStateCon):
        @contextmanager
        def fake_db():
            yield con

        return patch("src.trading.risk_manager._db_connection", new=fake_db)

    def test_brokers_do_not_overwrite_each_others_peak(self):
        con = _FakeDdStateCon()
        with self._db(con):
            self._risk("paper", 1_000_000.0).update_peak_balance()
            self._risk("kabu", 300_000.0).update_peak_balance()
            self._risk("kabu", 350_000.0).update_peak_balance()
            self._risk("paper", 900_000.0).update_peak_balance()
        self.assertEqual(con.rows, {"paper": 1_000_000.0, "kabu": 350_000.0})

    def test_dd_ratio_uses_own_broker_peak_only(self):
        con = _FakeDdStateCon({"paper": 1_000_000.0, "kabu": 300_000.0})
        with self._db(con):
            kabu_dd = self._risk("kabu", 270_000.0).get_current_dd_ratio()
            paper_dd = self._risk("paper", 900_000.0).get_current_dd_ratio()
        self.assertAlmostEqual(kabu_dd, 0.1)
        self.assertAlmostEqual(paper_dd, 0.1)

    def test_paper_dd_unchanged_after_migration(self):
        """移行で id = 1 の peak が paper の行になり、紙の DD は直す前と同じ値になる"""
        old_peak = 1_000_000.0
        # 直す前: (peak - 総資産) / peak = (1,000,000 - 800,000) / 1,000,000
        expected = (old_peak - 800_000.0) / old_peak
        con = _FakeDdStateCon({"paper": old_peak})
        with self._db(con):
            dd = self._risk("paper", 800_000.0).get_current_dd_ratio()
        self.assertAlmostEqual(dd, expected)

    def test_no_peak_for_new_broker_means_zero_dd(self):
        con = _FakeDdStateCon({"paper": 1_000_000.0})
        with self._db(con):
            dd = self._risk("kabu", 100_000.0).get_current_dd_ratio()
        self.assertAlmostEqual(dd, 0.0)


class TestDdStateMigration(unittest.TestCase):
    """dd_state を Broker ごとに分ける移行の SQL（#1787）"""

    def _sql(self) -> str:
        from pathlib import Path

        import src.utils.db.migration_runner as runner

        path = Path(runner.__file__).parent / "migrations" / "0008_dd_state_per_broker_postgres.sql"
        return path.read_text(encoding="utf-8")

    def test_existing_row_becomes_paper(self):
        sql = self._sql()
        self.assertIn("SET broker_name = 'paper' WHERE broker_name IS NULL AND id = 1", sql)

    def test_migration_is_rerunnable(self):
        sql = self._sql()
        self.assertIn("ADD COLUMN IF NOT EXISTS broker_name", sql)
        self.assertIn("CREATE UNIQUE INDEX IF NOT EXISTS", sql)
        self.assertIn("CREATE SEQUENCE IF NOT EXISTS", sql)

    def test_broker_name_defaults_to_paper(self):
        """broker_name を書かない今までの書き手の行は paper の行になる"""
        sql = self._sql()
        self.assertIn("ALTER COLUMN broker_name SET DEFAULT 'paper'", sql)
        # 既定値を付けても NOT NULL と一意の索引は残す
        self.assertIn("ALTER COLUMN broker_name SET NOT NULL", sql)
        self.assertIn("uq_dd_state_broker_name ON dd_state (broker_name)", sql)


if __name__ == "__main__":
    unittest.main()
