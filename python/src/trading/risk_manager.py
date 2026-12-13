"""
RiskManager — 自動売買リスク管理

OrderExecutionPipeline が注文を送信する前にゲートチェックを行い、
過大なリスクを伴う取引を自動的にブロックする。

ルール:
    1. 1日の最大損失額 = 口座残高の 2% まで
    2. 1銘柄の最大ポジション = 口座残高の 10% まで
    3. 当日の連続損失 3 回でその日の取引停止
    4. 最大保有銘柄数 = 10 銘柄
"""

import math
import os
from typing import Optional

from config.settings import (
    DEFAULT_MAX_DAILY_LOSS_RATE,
    DEFAULT_STOP_LOSS_PCT,
    HALF_KELLY,
    MAX_CONSECUTIVE_LOSSES,
    MAX_DAILY_LOSS_RATE,
    MAX_POSITION_RATE,
    MAX_POSITIONS,
)
from config.trading_policy import (
    DEFAULT_AVG_LOSS,
    DEFAULT_AVG_WIN,
    DEFAULT_WIN_RATE,
    KELLY_REGIME_MULTIPLIERS,
    MAX_ACCEPTABLE_DRAWDOWN,
    VIX_POSITION_SCALE,
    VIX_SPIKE_THRESHOLD,
)
from src.domain.trading_rules import get_lot_size
from src.trading.brokers.base import BrokerBase, OrderSide
from src.trading.consecutive_losses import count_leading_losses, recent_paper_closed_pnls
from src.trading.daily_loss_window import daily_loss_window_start
from src.trading.position_size_reason import REASON_PRICE, note_zero_size, zero_size_reason
from src.trading.position_valuation import broker_positions_valuation, count_short_positions
from src.trading.sl_tp_params import positive_pct_param
from src.trading.trade_pnl_source import (
    CONSECUTIVE_LOSS_SOURCE_UNAVAILABLE,
    DAILY_LOSS_SOURCE_UNAVAILABLE,
    source_unavailable_status,
    trade_pnl_consecutive_losses,
    trade_pnl_daily_loss,
)
from src.trading.types import TradingGateStatus
from src.trading.vix_fetch import fetch_latest_vix  # 分けた先から同じ名前で読む（#1851）
from src.trading.vix_run_cache import VixRunCache
from src.utils.db._connection import _db_connection
from src.utils.logger import get_logger
from src.utils.optimal_params_loader import get_optimal_params

logger = get_logger(__name__)

DAILY_LOSS_RATE_ENV = "MAX_DAILY_LOSS_RATE"
DISABLE_DAILY_LOSS_GUARD_ENV = "DISABLE_DAILY_LOSS_GUARD"

_SELECT_PEAK_SQL = "SELECT peak_balance FROM dd_state WHERE broker_name = %s"


def compute_vix_position_scale(vix: Optional[float]) -> float:
    """VIX 水準に応じたポジションスケール係数を返す（R-406）。

    - vix が閾値未満: scale = 1.0（縮小なし）
    - vix >= VIX_SPIKE_THRESHOLD、または None（分からない。#1508）: scale = VIX_POSITION_SCALE
    """
    if vix is not None and vix < VIX_SPIKE_THRESHOLD:
        return 1.0
    return VIX_POSITION_SCALE


def compute_dd_capital_scale(dd_ratio: float, max_dd: float) -> float:
    """DD 進行率に応じたポジションスケール係数を返す（非線形縮小・R-307）。

    - DD ≤ 0          : scale = 1.0（縮小なし）
    - DD = max_dd     : scale = 0.25（最大縮小）
    - 回復期          : DD が減れば scale も自動回復（関数の対称性）

    Args:
        dd_ratio: 現在のドローダウン率 (0.0〜1.0)
        max_dd: 許容最大ドローダウン率（設定値）

    Returns:
        ポジションスケール係数 [0.25, 1.0]
    """
    if dd_ratio <= 0.0 or max_dd <= 0.0:
        return 1.0
    t = min(1.0, dd_ratio / max_dd)
    scale = 1.0 - 0.75 * (t**2)
    return max(0.25, float(scale))


class RiskManager:
    def __init__(
        self,
        broker: BrokerBase,
        market: Optional[str] = None,
        symbol: Optional[str] = None,
    ):
        self._broker = broker
        self._market = market
        self.stop_loss_pct: Optional[float] = None
        self.take_profit_pct: Optional[float] = None
        # 直前の calc_position_size が 0 を返した理由（#1734）
        self.zero_reason: Optional[str] = None
        # 総資産と VIX は発注ループ中に銘柄ごとに参照されるため、インスタンス単位でキャッシュする
        self._total_equity_cache: Optional[float] = None
        self._unvalued_symbols: list[str] = []  # 総資産から評価できずに除いた保有（#3188）
        self._vix_cache = VixRunCache(lambda: fetch_latest_vix())  # 日付が変われば読み直す

        # Kelly 入力パラメータ（BT実績値をロード、なければデフォルト値）
        self.kelly_win_rate: float = DEFAULT_WIN_RATE
        self.kelly_avg_win: float = DEFAULT_AVG_WIN
        self.kelly_avg_loss: float = DEFAULT_AVG_LOSS

        if market is not None and symbol is not None:
            params = get_optimal_params(market, symbol)
            if params is not None:
                label = f"{market}_{symbol}"
                self.stop_loss_pct = positive_pct_param(params, "stop_loss_pct", label)
                self.take_profit_pct = positive_pct_param(params, "take_profit_pct", label)
                logger.debug(
                    f"[{market}_{symbol}] optimal_params.json から SL/TP を自動ロード: "
                    f"stop_loss_pct={self.stop_loss_pct}, take_profit_pct={self.take_profit_pct}"
                )
                raw_metrics = params.get("metrics")
                metrics = raw_metrics if isinstance(raw_metrics, dict) else {}
                self.kelly_win_rate = float(metrics.get("win_rate", DEFAULT_WIN_RATE))
                self.kelly_avg_win = float(metrics.get("avg_win", DEFAULT_AVG_WIN))
                self.kelly_avg_loss = float(metrics.get("avg_loss", DEFAULT_AVG_LOSS))
                logger.debug(
                    f"[{market}_{symbol}] BT実績Kelly値をロード: "
                    f"win_rate={self.kelly_win_rate}, avg_win={self.kelly_avg_win}, "
                    f"avg_loss={self.kelly_avg_loss}"
                )
            else:
                logger.warning(
                    f"[{market}_{symbol}] optimal_params.json が見つからないか未登録のため "
                    f"take_profit_pct は None を使用します"
                )
            if self.stop_loss_pct is None and DEFAULT_STOP_LOSS_PCT > 0:
                # 最適化は損切り無しで回しており、null のままだと損切りが一度も発動しない（#880）
                self.stop_loss_pct = float(DEFAULT_STOP_LOSS_PCT)
                logger.warning(
                    f"[{market}_{symbol}] stop_loss_pct が null のため、"
                    f"既定の損切りの線 DEFAULT_STOP_LOSS_PCT={self.stop_loss_pct} を使う"
                )

    # ------------------------------------------------------------------
    # SL/TP チェック
    # ------------------------------------------------------------------

    def check_sl_tp(
        self, avg_price: float, current_price: float, is_short: bool = False
    ) -> tuple[bool, bool, str]:
        """ポジションの含み損益率が SL/TP 閾値を超えているか判定する。

        is_short=True は空売りで、avg_price を売り建ての単価とし値上がりを損とする（#1120）。

        Returns:
            (sl_triggered, tp_triggered, reason)
            SL と TP が同時に成立することはないため、sl_triggered が True のとき tp_triggered は False。
        """
        if avg_price <= 0:
            return False, False, ""
        pnl_pct = (current_price - avg_price) / avg_price * (-1.0 if is_short else 1.0)
        sl_triggered = self.stop_loss_pct is not None and pnl_pct <= -self.stop_loss_pct
        tp_triggered = (
            not sl_triggered
            and self.take_profit_pct is not None
            and pnl_pct >= self.take_profit_pct
        )
        if sl_triggered and self.stop_loss_pct is not None:
            reason = f"SL発動: pnl={pnl_pct:.2%} <= -{self.stop_loss_pct:.2%}"
        elif tp_triggered and self.take_profit_pct is not None:
            reason = f"TP発動: pnl={pnl_pct:.2%} >= {self.take_profit_pct:.2%}"
        else:
            reason = ""
        return sl_triggered, tp_triggered, reason

    # ------------------------------------------------------------------
    # メインゲートチェック
    # ------------------------------------------------------------------

    def is_trading_allowed(self) -> bool:
        """
        全リスクルールを一括チェックする。
        一つでも違反があれば False を返す。
        """
        return self.evaluate_trading_gate().is_allowed

    def evaluate_trading_gate(self) -> TradingGateStatus:
        """発注可否と停止理由の詳細を返す。"""
        balance = self._broker.get_balance()
        positions = self._broker.get_positions()
        n_positions = len(positions) + count_short_positions(self._broker)
        daily_loss_limit = self._resolve_daily_loss_limit(balance)
        # 上限が無い朝は数えないので None のまま（#2825）
        daily_loss: Optional[float] = None

        if daily_loss_limit is not None:
            daily_loss = self._get_daily_realized_loss()
            if daily_loss is None:  # 数える元が無い・読めない（#995）
                return source_unavailable_status(
                    DAILY_LOSS_SOURCE_UNAVAILABLE, None, daily_loss_limit, None, n_positions
                )

        # ルール 1: 当日損失上限
        if (
            daily_loss_limit is not None
            and daily_loss is not None
            and daily_loss >= daily_loss_limit
        ):
            reason = (
                f"日次損失上限に到達: 損失={daily_loss:.0f}円 / " f"上限={daily_loss_limit:.0f}円"
            )
            logger.warning(f"[risk] {reason} → 新規発注停止")
            return TradingGateStatus(
                is_allowed=False,
                stop_active=True,
                reason_code="daily_loss_limit",
                reason=reason,
                daily_loss=daily_loss,
                daily_loss_limit=daily_loss_limit,
                consecutive_losses=None,  # 数える前に止めた（#2825）
                consecutive_loss_limit=MAX_CONSECUTIVE_LOSSES,
                position_count=n_positions,
                max_positions=MAX_POSITIONS,
            )

        # ルール 3: 連続損失
        consecutive = self._get_consecutive_losses()
        if consecutive is None:
            return source_unavailable_status(
                CONSECUTIVE_LOSS_SOURCE_UNAVAILABLE, daily_loss, daily_loss_limit, None, n_positions
            )
        if consecutive >= MAX_CONSECUTIVE_LOSSES:
            reason = f"連続損失 {consecutive} 回 >= {MAX_CONSECUTIVE_LOSSES} 回"
            logger.warning(f"[risk] {reason} → 当日取引停止")
            return TradingGateStatus(
                is_allowed=False,
                stop_active=True,
                reason_code="consecutive_losses",
                reason=reason,
                daily_loss=daily_loss,
                daily_loss_limit=daily_loss_limit,
                consecutive_losses=consecutive,
                consecutive_loss_limit=MAX_CONSECUTIVE_LOSSES,
                position_count=n_positions,
                max_positions=MAX_POSITIONS,
            )

        # ルール 4: 最大保有銘柄数
        if n_positions >= MAX_POSITIONS:
            reason = f"保有銘柄数上限: {n_positions} >= {MAX_POSITIONS}"
            logger.warning(f"[risk] {reason} → 新規買い停止")
            return TradingGateStatus(
                is_allowed=False,
                stop_active=False,
                reason_code="max_positions",
                reason=reason,
                daily_loss=daily_loss,
                daily_loss_limit=daily_loss_limit,
                consecutive_losses=consecutive,
                consecutive_loss_limit=MAX_CONSECUTIVE_LOSSES,
                position_count=n_positions,
                max_positions=MAX_POSITIONS,
            )

        return TradingGateStatus(
            is_allowed=True,
            stop_active=False,
            daily_loss=daily_loss,
            daily_loss_limit=daily_loss_limit,
            consecutive_losses=consecutive,
            consecutive_loss_limit=MAX_CONSECUTIVE_LOSSES,
            position_count=n_positions,
            max_positions=MAX_POSITIONS,
        )

    # ------------------------------------------------------------------
    # ポジションサイジング
    # ------------------------------------------------------------------

    def calc_position_size(
        self,
        symbol: str,
        price: float,
        win_rate: Optional[float] = None,
        avg_win: Optional[float] = None,
        avg_loss: Optional[float] = None,
        confidence_ratio: float = 1.0,
        market_regime: Optional[str] = None,
    ) -> int:
        """
        ハーフ Kelly 基準で発注株数を計算する。

        Args:
            symbol: 銘柄コード
            price: 発注価格（成行時は現在値を渡す）
            win_rate: 勝率（バックテスト実績 or デフォルト 55%）。None の場合は BT実績値を参照。
            avg_win: 平均利益率（デフォルト 1.5%）。None の場合は BT実績値を参照。
            avg_loss: 平均損失率（デフォルト 0.8%）。None の場合は BT実績値を参照。
            confidence_ratio: モデル信頼度係数（1/(1+model_std)）。1.0=最大信頼度。
                              モデル間分散が大きいほど小さくなり、ポジションを縮小する。

        Returns:
            発注株数（市場別の最低売買単位に切り捨て。日本株は 100 株単位。0 になる場合は 0）
        """
        if win_rate is None:
            win_rate = self.kelly_win_rate
        if avg_win is None:
            avg_win = self.kelly_avg_win
        if avg_loss is None:
            avg_loss = self.kelly_avg_loss

        balance = self._broker.get_balance()
        self.zero_reason = None

        if avg_win == 0.0 or avg_loss == 0.0:
            logger.warning(
                f"[{symbol}] Kelly計算: avg_win={avg_win}, avg_loss={avg_loss} "
                "のいずれかが0.0です。ポジションサイズが0になる可能性があります"
            )

        # Kelly 比率
        if avg_win <= 0 or avg_loss <= 0:
            kelly = 0.0
        else:
            kelly = (win_rate * avg_win - (1 - win_rate) * avg_loss) / avg_win

        kelly = max(0.0, min(kelly, 1.0))  # クリッピング
        invest_amount = balance * kelly * HALF_KELLY

        # レジーム別補正
        if market_regime is not None:
            regime_mult = KELLY_REGIME_MULTIPLIERS.get(market_regime, 1.0)
            invest_amount = invest_amount * regime_mult
            logger.debug(
                f"[risk] {symbol}: レジーム補正 regime={market_regime} mult={regime_mult:.2f}"
            )

        # 1銘柄上限キャップ
        max_amount = balance * MAX_POSITION_RATE
        invest_amount = min(invest_amount, max_amount)

        if price <= 0:
            self.zero_reason = note_zero_size(symbol, REASON_PRICE)
            return 0

        qty = base_qty = int(invest_amount / price)

        # モデル信頼度によるポジション縮小
        confidence_ratio = max(0.0, min(confidence_ratio, 1.0))
        qty = int(qty * confidence_ratio)

        # R-307: DD適応型スケール（DD進行中は非線形縮小）
        dd_ratio = self.get_current_dd_ratio()
        dd_scale = compute_dd_capital_scale(dd_ratio, MAX_ACCEPTABLE_DRAWDOWN)
        if dd_scale < 1.0:
            logger.info(
                f"[risk] {symbol}: DD適応縮小 dd={dd_ratio:.1%} "
                f"max_dd={MAX_ACCEPTABLE_DRAWDOWN:.1%} scale={dd_scale:.2f}"
            )
        qty = int(qty * dd_scale)

        vix = self._vix_cache.get()  # R-406: VIX 急騰時のポジション縮小（1回の発注で1度だけ読む）
        vix_scale = compute_vix_position_scale(vix)
        if vix_scale < 1.0:
            vix_text = "不明" if vix is None else f"{vix:.1f}"
            logger.info(
                f"[risk] {symbol}: VIX急騰または不明によるポジション縮小 "
                f"vix={vix_text} threshold={VIX_SPIKE_THRESHOLD:.1f} scale={vix_scale:.2f}"
            )
        qty = int(qty * vix_scale)

        # 市場別の最低売買単位に丸める（日本株=100株単位、米国株=1株。市場不明時は100株）
        lot = get_lot_size(self._market)
        qty = (qty // lot) * lot
        if qty == 0:
            scales = {"confidence": confidence_ratio, "dd": dd_scale, "vix": vix_scale}
            reason = zero_size_reason(kelly, invest_amount, price, base_qty, lot, scales)
            self.zero_reason = note_zero_size(symbol, reason)

        logger.debug(
            f"[risk] {symbol}: balance={balance:.0f} kelly={kelly:.3f} "
            f"invest={invest_amount:.0f} confidence={confidence_ratio:.3f} "
            f"dd_scale={dd_scale:.2f} qty={qty}"
        )
        return qty

    # ------------------------------------------------------------------
    # R-307: DD適応型資本配分
    # ------------------------------------------------------------------

    def get_total_equity(self) -> float:
        """総資産（現金残高 + 保有ポジション時価評価額）を返す（#696）。

        現金残高のみを DD 判定に使うと、資金を株に振り向けるほど「損失」と誤判定され
        DD適応縮小が不当に働き続けるため、総資産を基準にする。
        発注ループ中は銘柄ごとに参照されるためインスタンス単位でキャッシュする
        （買付は現金→株の振替であり総資産は変動しないため、ラン中の再計算は不要）。
        """
        if self._total_equity_cache is not None:
            return self._total_equity_cache

        balance = self._broker.get_balance()
        # 買い持ちの時価に、空売りの含み損益を足す（#1148）
        value, self._unvalued_symbols = broker_positions_valuation(self._broker, logger)
        self._total_equity_cache = balance + value
        return self._total_equity_cache

    def update_peak_balance(self) -> None:
        """総資産が過去最高値を超えた場合に peak_balance を更新する。
        run_daily_orders の先頭で呼び出すこと。
        基準は Broker ごと（broker_name）に分けて持つ（#1787）。
        評価できない保有が1つでもある日は書き換えない（#3188）。空売りの含み損を0とした
        高すぎる総資産が最高値に残ると、評価が戻った後も DD が大きく出続けるため。
        """
        current = self.get_total_equity()
        name = self._broker.broker_name
        if self._unvalued_symbols:
            logger.warning(
                f"[risk] 評価できない保有があるため peak_balance を書き換えない "
                f"broker={name} symbols={','.join(self._unvalued_symbols)}"
            )
            return
        with _db_connection() as con:
            row = con.execute(_SELECT_PEAK_SQL, [name]).fetchone()
            if row is None:
                con.execute(
                    "INSERT INTO dd_state (broker_name, peak_balance) VALUES (%s, %s)"
                    " ON CONFLICT (broker_name) DO NOTHING",
                    [name, current],
                )
            elif current > float(row[0]):
                con.execute(
                    "UPDATE dd_state SET peak_balance = %s WHERE broker_name = %s",
                    [current, name],
                )

    def get_current_dd_ratio(self) -> float:
        """自分の Broker の peak_balance と総資産の差分比で、DD 率を返す（#1787）。"""
        current = self.get_total_equity()
        with _db_connection() as con:
            row = con.execute(_SELECT_PEAK_SQL, [self._broker.broker_name]).fetchone()
        if row is None or float(row[0]) <= 0:
            return 0.0
        peak = float(row[0])
        return max(0.0, (peak - current) / peak)

    # ------------------------------------------------------------------
    # 内部ヘルパー
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_daily_loss_rate() -> float | None:
        if os.getenv(DISABLE_DAILY_LOSS_GUARD_ENV, "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }:
            logger.info(
                f"[risk] {DISABLE_DAILY_LOSS_GUARD_ENV}=1 のため日次損失ガードを無効化します"
            )
            return None

        # 戻す先は環境から読んだ settings の値ではなくコードの既定（#2274）
        default_rate = f"{DEFAULT_MAX_DAILY_LOSS_RATE:.2%}"
        raw_value = os.getenv(DAILY_LOSS_RATE_ENV)
        if raw_value is None or raw_value.strip() == "":
            # .env にだけ書かれた値は os の環境に無く、settings を通って来る（#2274）
            if not math.isfinite(MAX_DAILY_LOSS_RATE) or MAX_DAILY_LOSS_RATE >= 1:
                logger.warning(
                    f"[risk] settings の {DAILY_LOSS_RATE_ENV}={MAX_DAILY_LOSS_RATE!r} は"
                    f"有限で 1 未満の率でないため既定値 {default_rate} を使用します"
                )
                return DEFAULT_MAX_DAILY_LOSS_RATE
            # 0 以下は os の環境の道と同じく無効にする。上限0円で毎朝止めない（#2962）
            if MAX_DAILY_LOSS_RATE <= 0:
                logger.info(
                    f"[risk] settings の {DAILY_LOSS_RATE_ENV}<=0 のため日次損失ガードを無効化します"
                )
                return None
            return MAX_DAILY_LOSS_RATE

        try:
            rate = float(raw_value)
        except ValueError:
            logger.warning(
                f"[risk] {DAILY_LOSS_RATE_ENV}={raw_value!r} を解釈できないため"
                f"既定値 {default_rate} を使用します"
            )
            return DEFAULT_MAX_DAILY_LOSS_RATE

        # nan・inf は比べた結果がいつも偽で、1 以上は残高以上の上限になり、
        # どちらも止めが記録なしに外れるので既定値に戻す（#2250）
        if not math.isfinite(rate) or rate >= 1:
            logger.warning(
                f"[risk] {DAILY_LOSS_RATE_ENV}={raw_value!r} は有限で 1 未満の率でないため"
                f"既定値 {default_rate} を使用します"
            )
            return DEFAULT_MAX_DAILY_LOSS_RATE

        if rate <= 0:
            logger.info(f"[risk] {DAILY_LOSS_RATE_ENV}<=0 のため日次損失ガードを無効化します")
            return None
        return rate

    def _resolve_daily_loss_limit(self, balance: float) -> float | None:
        rate = self._resolve_daily_loss_rate()
        if rate is None:
            return None
        return balance * rate

    def _get_daily_realized_loss(self) -> Optional[float]:
        """daily_loss_window_start() から今までの確定損失合計（プラスが損失）を返す（#941・#2234）

        紙は約定を書いた時刻（settled_at、無い行は filled_at）で窓を見る（#3123）。
        """
        with _db_connection() as con:
            if self._broker.broker_name == "paper":
                row = con.execute(
                    """
                    SELECT COALESCE(SUM(realized_pnl), 0.0)
                    FROM paper_orders
                    WHERE status = 'filled'
                      AND side IN (%s, %s)
                      AND filled_at IS NOT NULL
                      AND COALESCE(settled_at, filled_at) >= %s
                      AND realized_pnl < 0
                    """,
                    [int(OrderSide.SELL), int(OrderSide.SHORT_COVER), daily_loss_window_start()],
                ).fetchone()
                return abs(float(row[0])) if row else 0.0

            # 紙以外は数える元が無い・読めないとき None（#995）
            return trade_pnl_daily_loss(con, self._broker.broker_name, daily_loss_window_start())

    def _get_consecutive_losses(self) -> Optional[int]:
        """日次損失と同じ区切りからの決済の、直近の連続損失回数を返す（#1311）"""
        window_start = daily_loss_window_start()
        with _db_connection() as con:
            if self._broker.broker_name == "paper":
                rows = recent_paper_closed_pnls(con, window_start, MAX_CONSECUTIVE_LOSSES)
                return count_leading_losses(rows)
            # 紙以外は数える元が無い・読めないとき None（#995）
            return trade_pnl_consecutive_losses(
                con, self._broker.broker_name, window_start, MAX_CONSECUTIVE_LOSSES
            )
