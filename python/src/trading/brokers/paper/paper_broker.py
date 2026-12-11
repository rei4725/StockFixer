"""
PaperBroker — 仮想売買（ペーパートレード）Broker

kabu STATION® API が利用できない環境（APIキー未取得・テスト等）での
動作確認用 Broker 実装。

- 注文は yfinance の翌営業日始値で約定扱いにする
- ポジション・残高・注文履歴は DuckDB の paper_* テーブルで永続化
- BrokerBase と同一インターフェースのため、mode 変更だけで本番切り替え可能
"""

import math
import uuid
from datetime import date, datetime
from typing import Any, Optional

import pandas as pd

from config.settings import PAPER_INITIAL_BALANCE
from src.domain.ports import MarketDataPort, TradeDiffSink
from src.trading.brokers.base import BrokerBase, OrderSide, OrderType
from src.trading.brokers.paper import settle_outcome as so
from src.trading.brokers.paper import split_adjust as sa
from src.trading.brokers.paper.bar_timing import bar_close_utc as _bar_close_utc
from src.trading.brokers.paper.bar_timing import bar_closed as _bar_closed
from src.trading.brokers.paper.bar_timing import bar_date_jst as _bar_date_jst
from src.trading.brokers.paper.bar_timing import created_after_bar_close as _created_after_bar_close
from src.trading.brokers.paper.bar_timing import held_limit_bar_position as _held_limit_bar_position
from src.trading.brokers.paper.bar_timing import parse_predicted_date as _parse_predicted_date
from src.trading.brokers.paper.fill import apply_fill
from src.trading.brokers.paper.fill import claim_pending as _claim_pending
from src.trading.brokers.paper.fill import limit_fill_price, record_trade_diff
from src.trading.brokers.paper.held_limit import closed_bar_reaches_limit
from src.trading.brokers.paper.order_queries import (
    read_pending_buy_symbols,
    read_realized_pnl,
    read_rule_buy_symbols_placed,
    read_today_orders,
)
from src.trading.brokers.paper.pending_short import read_pending_shorts
from src.trading.brokers.paper.position_rows import long_position_row, short_position_row
from src.trading.brokers.paper.settle_outcome import SettleOutcome
from src.trading.brokers.paper.short_registration import (
    register_short,
)
from src.trading.brokers.paper.short_registration import (
    undo_short_registration as _undo_short_registration,
)
from src.trading.paper_cash_events import (
    PaperCashEventsUnavailableError,
    deposits_between,
    load_cash_events,
)
from src.trading.position_valuation import (
    long_positions_unrealized_pnl,
    short_positions_unrealized_pnl,
)
from src.utils.db._connection import _db_connection
from src.utils.japan_time import now_jst
from src.utils.logger import get_logger

logger = get_logger(__name__)

_INITIAL_BALANCE = PAPER_INITIAL_BALANCE
# 保有の評価に使う最後の足の古さの上限（暦日）。連休の前の営業日の足は使い、売買停止の足は使わない
_PRICE_MAX_AGE_DAYS = 7


def _today_jst() -> date:
    """約定のジョブを回した日（JST）。テストで差し替える"""
    return now_jst().date()


def _now_jst() -> datetime:
    """約定のジョブを回した時刻（JST、tz つき）。足が引けたかの判定に使う。テストで差し替える"""
    return now_jst()


class PaperBroker(BrokerBase):
    """
    ペーパートレード用 Broker。APIキー不要で完全動作する。

    約定ルール:
        成行注文 → 翌営業日の始値で約定（yfinance から取得）
        指値注文 → 翌営業日の安値 <= 指値 <= 高値 なら約定、それ以外は失効
    """

    broker_name = "paper"

    def __init__(
        self,
        market_data_port: MarketDataPort,
        trade_diff_sink: TradeDiffSink,
    ) -> None:
        self._market_data = market_data_port
        self._trade_diff_sink = trade_diff_sink
        # 直前の settle_pending_orders で、例外のため pending に残した注文の件数（#1088）
        self.last_settle_errors = 0
        # 直前の settle_pending_orders で、場中の足で指値未達のため引け待ちに据え置いた件数（#2307）
        self.last_settle_held_limit = 0
        # 直前の settle_pending_orders の、注文ごとの行き先と理由（#2876）
        self.last_settle_outcomes: list[SettleOutcome] = []

    def get_token(self) -> str:
        """ペーパートレードはトークン不要。ダミー文字列を返す"""
        return "paper_mode"

    # ------------------------------------------------------------------
    # 注文
    # ------------------------------------------------------------------

    def send_order(
        self,
        symbol: str,
        side: OrderSide,
        qty: int,
        price: float = 0.0,
        order_type: OrderType = OrderType.MARKET,
    ) -> dict[str, Any]:
        """
        注文を DuckDB に記録し、翌営業日始値で仮約定させる。
        実際の約定は settle_pending_orders() が翌日の実行時に処理する。
        """
        order_id = str(uuid.uuid4())[:12]
        sym = symbol.replace(".T", "")
        # PaperBroker は東証銘柄専用（settle で f"{symbol}.T" を組み立てる）ため market は "jp"。
        # ここで確定させることで、メタデータ補完（_link_paper_order_metadata）を経由しない
        # 発注経路でも market が NULL にならず、エクイティ再構成の時価評価が機能する。
        splits: Any = None
        if side == OrderSide.SHORT:
            # 分割前の空売りの保有に分割後の値段を混ぜて平均しないよう、先に直す（#1086）
            splits = sa.adjust_stored_short_for_splits(self._market_data, sym)
        with _db_connection() as con:
            if side == OrderSide.BUY:
                # 約定待ちの買いは保有にも残高にも出ないため、次の回が同じ銘柄を重ねて買う（#802）
                waiting = con.execute(
                    "SELECT order_id FROM paper_orders "
                    "WHERE symbol=%s AND side=%s AND status='pending' LIMIT 1",
                    [sym, int(OrderSide.BUY)],
                ).fetchone()
                if waiting:
                    logger.warning(
                        f"[paper] {sym}: 買いが約定待ち（order_id={waiting[0]}）のため、"
                        "次の買いを受けない"
                    )
                    return {
                        "order_id": "",
                        "status": "rejected",
                        "message": "pending buy exists",
                    }
            con.execute(
                """
                INSERT INTO paper_orders
                    (order_id, market, symbol, side, qty, price, order_type, status, created_at)
                VALUES (%s, 'jp', %s, %s, %s, %s, %s, 'pending', CURRENT_TIMESTAMP)
                """,
                [order_id, sym, int(side), qty, price, int(order_type)],
            )
            if side == OrderSide.SHORT:
                # paper_short_positions に即時仮登録（加重平均単価更新）
                register_short(con, sym, order_id, qty, price, splits)
            elif side == OrderSide.SHORT_COVER:
                # SHORT_COVER は settle_pending_orders() で実現損益を確定する（pending 記録のみ）
                pass
        logger.info(
            f"[paper] 注文受付: order_id={order_id} symbol={symbol} "
            f"side={side.name} qty={qty} order_type={order_type.name}"
        )
        return {
            "order_id": order_id,
            "status": "pending",
            "message": "paper order queued",
        }

    def cancel_order(self, order_id: str) -> dict[str, Any]:
        """pending 状態の注文をキャンセルする（空売りは send_order の即時の仮登録も戻す）"""
        with _db_connection() as con:
            pending = con.execute(
                "SELECT symbol, side, qty, price, created_at FROM paper_orders "
                "WHERE order_id=%s AND status='pending'",
                [order_id],
            ).fetchone()
            con.execute(
                "UPDATE paper_orders SET status='cancelled' WHERE order_id=%s AND status='pending'",
                [order_id],
            )
            if pending and int(pending[1]) == int(OrderSide.SHORT):
                sym = str(pending[0])
                splits = sa.fetch_splits(self._market_data, sym)
                _undo_short_registration(con, sym, int(pending[2]), pending[3], splits, pending[4])
        logger.info(f"[paper] 注文キャンセル: order_id={order_id}")
        return {
            "order_id": order_id,
            "status": "cancelled",
            "message": "paper order cancelled",
        }

    def held_limit_reached(
        self,
        symbol: str,
        side: int,
        limit_price: float,
        market: str | None,
        predicted_at: Any,
        created_at: Any,
        *,
        require_closed_bar: bool = False,
    ) -> bool:
        """据え置いた指値が、注文が有効だった日の引けた足で届いたか（#2992）

        settle_pending_orders と同じ足（"2d"）と判定を使う。足を読めないときは投げる。
        require_closed_bar のときは、引けた足が足に無いと投げる（#3029）。
        """
        hist = self._market_data.get_ohlcv(f"{symbol.replace('.T', '')}.T", "2d")
        return closed_bar_reaches_limit(
            hist,
            market,
            side,
            limit_price,
            predicted_at,
            created_at,
            _today_jst(),
            _now_jst(),
            require_closed_bar=require_closed_bar,
        )

    def settle_pending_orders(self) -> list[dict[str, Any]]:
        """
        pending 状態の注文を yfinance の当日始値で約定処理する。
        スケジューラーから市場開始直後（9:05 頃）に呼び出す。

        Returns:
            約定した注文のリスト
        """
        # Phase 1: ペンディング注文を読み込む（接続をすぐに解放）。出た順に約定させ、
        # 同じ銘柄の返済が先の空売りより先に約定しないようにする（#1225）
        with _db_connection() as con:
            rows = con.execute(
                "SELECT order_id, market, predicted_at, symbol, side, qty, price, "
                "signal_price, order_type, created_at "
                "FROM paper_orders WHERE status='pending' ORDER BY created_at, order_id"
            ).fetchall()

        settled = []
        errors = 0  # 例外で約定できず pending に残した件数
        held_limit = 0  # 場中の足で指値未達のため引け待ちに据え置いた件数（#2307）
        outcomes: list[SettleOutcome] = []  # 注文ごとの行き先と理由（#2876）

        def note(outcome: str, reason: str) -> None:
            outcomes.append(SettleOutcome(str(order_id), str(symbol), int(side), outcome, reason))

        for (
            order_id,
            market,
            predicted_at,
            symbol,
            side,
            qty,
            limit_price,
            signal_price,
            order_type_val,
            created_at,
        ) in rows:
            ticker = f"{symbol}.T"
            try:
                hist = self._market_data.get_ohlcv(ticker, "2d")
                if hist.empty:
                    logger.warning(f"[paper] {symbol}: 株価取得失敗、スキップ")
                    note(so.PRICE_UNAVAILABLE, "株価取得失敗")
                    continue

                # 9:05 時点で当日の行がまだ無いと、最後の行はシグナルを作った日以前の行になる。
                # その行で約定させると前営業日の値段で約定してしまうため、pending のまま
                # 据え置いて次回リトライさせる（当日の値を見ていないので指値の失効も判断しない）。
                signal_date = _parse_predicted_date(predicted_at)
                bar_date = _bar_date_jst(hist.index[-1])
                today = _today_jst()
                is_limit = order_type_val != int(OrderType.MARKET)
                # 場中の足で据え置いた指値は、次の回で前の日の引けた足で判定する（#2108）
                held_pos = None
                if is_limit and market != "us":
                    held_pos = _held_limit_bar_position(
                        hist, signal_date, created_at, today, _now_jst()
                    )
                if held_pos is not None:
                    bar_date = _bar_date_jst(hist.index[held_pos])
                    logger.info(
                        f"[paper] {symbol}: 据え置いた指値を引けた足（足={bar_date}）で判定する"
                    )
                elif signal_date is not None and bar_date <= signal_date:
                    logger.warning(
                        f"[paper] {symbol}: 当日の行が未取得（最後の行={bar_date} "
                        f"シグナル日={signal_date}）のため約定スキップ（pending 据え置き）"
                    )
                    note(
                        so.HELD_NO_BAR,
                        f"当日の行が未取得（最後の行={bar_date} シグナル日={signal_date}）",
                    )
                    continue
                # predicted_at を持たない注文（SL/TP・ルール・期限の手じまい）と、何日か据え置かれた
                # 注文も、今日（JST）の行でだけ約定させる。東証の休みの日は最後の行が前の営業日になる（#805）
                elif bar_date < today:
                    logger.warning(
                        f"[paper] {symbol}: 今日の行が未取得（最後の行={bar_date} "
                        f"今日={today}）のため約定スキップ（pending 据え置き）"
                    )
                    note(so.HELD_NO_BAR, f"今日の行が未取得（最後の行={bar_date} 今日={today}）")
                    continue
                # 引けの後に出た注文（遅れた 9:05 の約定が 16:30 のルールの発注の後に走ったときなど）を、
                # 注文より前の始値で約定させない。翌営業日の足で約定させる。us は東証の引けで区切らない
                elif market != "us" and _created_after_bar_close(created_at, bar_date):
                    logger.warning(
                        f"[paper] {symbol}: 注文が足の日の引けの後（created_at={created_at}、"
                        f"足={bar_date}）のため約定スキップ（pending 据え置き）"
                    )
                    note(so.HELD_AFTER_CLOSE, f"注文が足の日の引けの後（足={bar_date}）")
                    continue

                today_row = hist.iloc[-1 if held_pos is None else held_pos]
                open_price = float(today_row["Open"])
                high_price = float(today_row["High"])
                low_price = float(today_row["Low"])

                # yfinance が NaN の OHLC を返すことがある（hist.empty は通過する）。
                # NaN のまま約定させると fill_price / 残高 / avg_price が NaN 汚染するため、
                # pending のまま据え置いて次回リトライさせる。
                if math.isnan(open_price) or math.isnan(high_price) or math.isnan(low_price):
                    logger.warning(
                        f"[paper] {symbol}: OHLC が NaN のため約定スキップ（pending 据え置き）"
                    )
                    note(so.HELD_NAN, f"OHLC が NaN（足={bar_date}）")
                    continue

                order = (side, qty, limit_price, signal_price, created_at)
                adjusted = sa.adjust_order_for_splits(self._market_data, symbol, order, open_price)
                if adjusted is None:
                    note(so.HELD_SPLIT, "分割の比の食い違いで直せない")
                    continue
                qty, limit_price, signal_price = adjusted

                if order_type_val == int(OrderType.MARKET):
                    fill_price = open_price
                else:  # 指値
                    limit_fill = limit_fill_price(
                        side, limit_price, open_price, high_price, low_price
                    )
                    if limit_fill is not None:
                        fill_price = limit_fill
                    elif market != "us" and not _bar_closed(bar_date, _now_jst()):
                        # 場中の足は寄りから数分の値動きしか持たない。引けた足で判定する（#2108）
                        logger.info(
                            f"[paper] {symbol}: 指値未達（場中の足={bar_date}）、"
                            "引けた足で判定するため pending 据え置き"
                        )
                        held_limit += 1
                        note(so.HELD_LIMIT, f"指値 {limit_price} 未達（場中の足={bar_date}）")
                        continue
                    else:
                        logger.info(f"[paper] {symbol}: 指値未達、失効")
                        with _db_connection() as con, con.transaction():
                            if not _claim_pending(con, order_id, symbol):
                                note(so.CLAIMED_ELSEWHERE, "別の約定の回が先に取った")
                                continue
                            con.execute(
                                "UPDATE paper_orders SET status='expired' WHERE order_id=%s",
                                [order_id],
                            )
                            if side == int(OrderSide.SHORT):
                                # cancel_order と同じく仮登録を戻す。行も分割で直してあるので、
                                # 分割の直しの後の株数と指値で引く（#1219）
                                _undo_short_registration(con, symbol, qty, limit_price)
                        note(so.EXPIRED, f"指値 {limit_price} 未達（足={bar_date}）")
                        continue

                # Phase 2: 約定処理（接続を再取得）。接続は自動確定のため、1件分を囲み、
                # 途中で落ちたら残高・保有・注文を全部戻して pending に残す（#1088）
                with _db_connection() as con, con.transaction():
                    # 読んだ後に別の約定の回が約定させた注文は飛ばす（#1419）
                    if not _claim_pending(con, order_id, symbol):
                        note(so.CLAIMED_ELSEWHERE, "別の約定の回が先に取った")
                        continue
                    if side == int(OrderSide.BUY):
                        cash = float(
                            con.execute("SELECT balance FROM paper_balance LIMIT 1").fetchone()[0]
                        )
                        if qty * fill_price > cash:
                            # 発注は約定待ちを引かない残高で株数を決めるので、ここで検算する（#802）
                            logger.warning(
                                f"[paper] {symbol}: 現金不足（要 {qty * fill_price:.0f} / "
                                f"残 {cash:.0f}）のため買いを約定させない（rejected）"
                            )
                            con.execute(
                                "UPDATE paper_orders SET status='rejected' WHERE order_id=%s",
                                [order_id],
                            )
                            need = f"要 {qty * fill_price:.0f} / 残 {cash:.0f}"
                            note(so.REJECTED_CASH, f"現金不足（{need}）")
                            continue
                    qty = apply_fill(con, order_id, symbol, side, qty, fill_price)
                    if qty <= 0:
                        # 保有の無い決済は約定させない（評価額に幻の現金と建玉を入れない、#1190）
                        con.execute(
                            "UPDATE paper_orders SET status='rejected' WHERE order_id=%s",
                            [order_id],
                        )
                        note(so.REJECTED_NO_POSITION, "保有の無い決済")
                        continue
                    if held_pos is None:
                        con.execute(
                            "UPDATE paper_orders SET status='filled', qty=%s, "
                            "fill_price=%s, filled_at=CURRENT_TIMESTAMP WHERE order_id=%s",
                            [qty, fill_price, order_id],
                        )
                    else:
                        # 前の日の引けた足で約定させた据え置きの指値は、足の日の引けで書く（#2999）
                        con.execute(
                            "UPDATE paper_orders SET status='filled', qty=%s, "
                            "fill_price=%s, filled_at=%s WHERE order_id=%s",
                            [qty, fill_price, _bar_close_utc(bar_date), order_id],
                        )
                diff_key = (market, symbol, predicted_at, side, signal_price, order_id)
                record_trade_diff(self._trade_diff_sink, diff_key, fill_price)
                logger.info(
                    f"[paper] 約定: {symbol} {OrderSide(side).name} {qty}株 @ {fill_price:.1f}円"
                )
                settled.append(
                    {
                        "order_id": order_id,
                        "symbol": symbol,
                        "side": int(side),  # 約定の知らせの明細に使う（#1876）
                        "fill_price": fill_price,
                        "qty": qty,
                    }
                )
                note(so.FILLED, f"約定 {qty}株 @ {fill_price:.1f}")

            except Exception as e:
                errors += 1
                logger.error(f"[paper] 約定処理エラー ({symbol}): {e}", exc_info=True)
                note(so.ERROR, f"約定処理エラー: {e}")

        self.last_settle_errors = errors
        self.last_settle_held_limit = held_limit
        self.last_settle_outcomes = outcomes
        if errors:
            logger.error(
                f"[paper] 約定処理の例外で pending に据え置いた注文: {errors} 件"
                "（当日の行が無い据え置きとは別）"
            )
        return settled

    # ------------------------------------------------------------------
    # 照会
    # ------------------------------------------------------------------

    def _latest_close(self, sym: str) -> float:
        """保有の評価に使う最新の終値。取れない・NaN・最後の足が古いときは NaN（#844）

        取得元の値（買値・売値）で埋めると損益0に見え、SL/TP や DD の判定が黙って外れる。
        """
        try:
            hist = self._market_data.get_ohlcv(f"{sym}.T", "2d")
        except Exception:
            logger.warning("[paper] %s: 株価取得失敗（評価できない）", sym, exc_info=True)
            return math.nan
        if hist.empty:
            logger.warning(f"[paper] {sym}: 株価が空（評価できない）")
            return math.nan
        close = float(hist["Close"].iloc[-1])
        bar_date = _bar_date_jst(hist.index[-1])
        if math.isnan(close) or (_today_jst() - bar_date).days > _PRICE_MAX_AGE_DAYS:
            logger.warning(f"[paper] {sym}: 終値が NaN か古い（最後の足={bar_date}、評価できない）")
            return math.nan
        return close

    def get_short_positions(self) -> list[dict[str, Any]]:
        """保有中の空売りポジション一覧を返す。

        Returns:
            list[dict]: [{"symbol": str, "qty": int, "pending_qty": int,
                          "avg_short_price": float, "current_price": float,
                          "unrealized_pnl": float | None}]
            qty は約定待ちの SHORT（仮登録）を含む（保有の上限に数える, #1146）。pending_qty は
            その約定待ちの株数で、avg_short_price と unrealized_pnl は約定した分だけで出す（#1225）。
            現在値が評価できない銘柄は current_price と unrealized_pnl が NaN になる。
            最初の SELECT の失敗は投げる（読めない日を0件にしない）。1行の処理の失敗は受け、
            その銘柄は NaN で pending_qty を qty にして返す（#1580）。
        """
        with _db_connection() as con:
            rows = con.execute(
                "SELECT symbol, qty, avg_short_price, updated_at "
                "FROM paper_short_positions WHERE qty > 0"
            ).fetchall()
            pending = read_pending_shorts(con) if rows else {}
        if not rows:
            return []

        return [
            short_position_row(self._market_data, self._latest_close, row, pending.get(str(row[0])))
            for row in rows
        ]

    def get_positions(self) -> list[dict[str, Any]]:
        """保有ポジション一覧を返す（現在価格・含み損益つき。評価できない銘柄は NaN）

        最初の SELECT の失敗は投げる（読めない日を0件にしない）。1行の処理の失敗は受ける（#1580）。
        """
        with _db_connection() as con:
            rows = con.execute(
                "SELECT symbol, qty, avg_price, updated_at FROM paper_positions WHERE qty > 0"
            ).fetchall()
        return [long_position_row(self._market_data, self._latest_close, row) for row in rows]

    def get_pending_buy_symbols(self) -> set[str]:
        """約定待ちの BUY がある銘柄コードを返す（get_positions は約定前の買いを含まない、#1137）"""
        with _db_connection() as con:
            return read_pending_buy_symbols(con)

    def get_rule_buy_symbols_placed_today(self) -> set[str]:
        """今日の 16:30 のルールの回が出した約定待ちの BUY の銘柄コードを返す（#1660）

        ルールの道は予想に紐づかないので predicted_at が空で、出た時刻は今日の引けの後になる。
        8:50 の道の注文（predicted_at を持つ・引けの前）と前の日より前の残りは入らない。
        """
        with _db_connection() as con:
            return read_rule_buy_symbols_placed(con, _today_jst(), _created_after_bar_close)

    def get_pnl_summary(self) -> dict[str, Any]:
        """
        損益サマリーを返す。

        Returns:
            {
                "realized_pnl": float,      # 通算実現損益
                "unrealized_pnl": float,    # 含み損益合計
                "total_pnl": float,         # 通算損益
                "balance": float,           # 現在残高
                "initial_balance": float | None,  # 元手と入金の和。入金が読めない回は None
                "trade_count": int,         # 約定済み売り取引数
                "started_at": str | None,   # 最初の約定日時
            }
        """
        with _db_connection() as con:
            realized_pnl, trade_count, started_at = read_realized_pnl(con)

        # 含み損益（現在ポジションから計算）
        # 評価できない（NaN の）保有は WARNING を出して飛ばす（#1162）
        unrealized_pnl = long_positions_unrealized_pnl(self.get_positions(), logger)
        # 空売りの含み損益も足す（#1148）
        unrealized_pnl += short_positions_unrealized_pnl(self.get_short_positions(), logger)

        balance = self.get_balance()
        # 元手に入金を足す。入金は利益に数えず、通算の率の分母に入れる（#2036）
        # 入金の表が読めない回は元手100万円で率を出さないよう None にする（#2416）
        initial_balance: Optional[float]
        try:
            deposits = load_cash_events(raise_on_error=True)
        except PaperCashEventsUnavailableError:
            logger.error("紙の口座の入金の出来事が読めないため元手を出さない", exc_info=True)
            initial_balance = None
        else:
            deposited = deposits_between(deposits, None, pd.Timestamp.max)
            initial_balance = float(_INITIAL_BALANCE) + deposited
        return {
            "realized_pnl": realized_pnl,
            "unrealized_pnl": unrealized_pnl,
            "total_pnl": realized_pnl + unrealized_pnl,
            "balance": balance,
            "initial_balance": initial_balance,
            "trade_count": trade_count,
            "started_at": started_at,
        }

    def get_balance(self) -> float:
        """現金余力（円）を返す"""
        with _db_connection() as con:
            row = con.execute("SELECT balance FROM paper_balance LIMIT 1").fetchone()
        return float(row[0]) if row else _INITIAL_BALANCE

    def get_orders(self) -> list[dict[str, Any]]:
        """当日の注文一覧を返す"""
        with _db_connection() as con:
            return read_today_orders(con)
