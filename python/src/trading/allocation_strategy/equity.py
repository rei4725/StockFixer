"""配分戦略(TQQQ/短期債)ペーパートレードの日次エクイティ系列を再構成する。

allocation_rebalance_log の各スナップショットは保有数量が変化しない区間の
開始点を表す。区間内は保有数量固定として日次終値でマークトゥマーケットする。
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional

import pandas as pd

from src.domain.market_close import MARKET_CLOSE
from src.domain.ports import MarketDataPort
from src.trading.allocation_strategy.repository import list_snapshots
from src.trading.allocation_strategy.split_check import fetch_us_splits, unrecorded_steps
from src.trading.allocation_strategy.types import AllocationSnapshot
from src.trading.brokers.paper.split_adjust import split_factor_since
from src.utils.logger import get_logger

logger = get_logger(__name__)

# 評価額の Series の attrs に置く、TQQQ と短期債の両方に実際の終値があった日の DatetimeIndex の鍵。
# 評価額は前の終値で埋めるので、週の終わりの終値が無い週を読み手が見分けるのに使う（#3787）
CLOSE_DAYS_ATTR = "close_days"


def _factor(splits: Optional[pd.Series], since: datetime) -> float:
    """since より後の分割の比の積。記録が None なら分割なしとして 1.0"""
    if splits is None:
        return 1.0
    return split_factor_since(splits, since) or 1.0


def _utcnow() -> datetime:
    """取得の時刻（UTC）。テストで差し替える時計"""
    return datetime.now(timezone.utc)


def _drop_unclosed_days(days: pd.DatetimeIndex, fetched_at: Optional[datetime]) -> pd.DatetimeIndex:
    """取得の時点で米国の引けを過ぎていない日（東部の当日以降）を終値の日から外す（#3800）。

    場中に取った当日の足は終値ではないので、前の終値で埋めた日と同じく欠けの日に数える。
    fetched_at が None か引けの後なら days をそのまま返す。
    """
    if fetched_at is None:
        return days
    tz, close_time = MARKET_CLOSE["us"]
    local = fetched_at.astimezone(tz)
    if local.time() >= close_time:
        return days
    return days[days < pd.Timestamp(local.date())]


def build_allocation_equity_series(
    snapshots: list[AllocationSnapshot],
    tqqq_prices: pd.Series,
    shy_prices: pd.Series,
    index: pd.DatetimeIndex,
    tqqq_splits: Optional[pd.Series] = None,
    shy_splits: Optional[pd.Series] = None,
    fetched_at: Optional[datetime] = None,
) -> pd.Series:
    """スナップショット履歴と日次終値から日次エクイティ系列を構成する（純粋ロジック）。

    Args:
        snapshots: 実行日時昇順のスナップショット一覧
        tqqq_prices: TQQQ の日次終値 Series
        shy_prices: SHY の日次終値 Series
        index: 評価日付の DatetimeIndex（昇順・正規化済み）
        tqqq_splits: TQQQ の分割の記録（index=権利落ちの日、値=比）。None は分割なし
        shy_splits: SHY の分割の記録。None は分割なし
        fetched_at: 値を取った時刻（タイムゾーン付き）。米国東部の引けの前なら、東部の当日以降の
            日を close_days から外す（#3800）。None は外さない

    終値は記録の入った分割で過去の足まで調整された値段で来るので、各スナップショットの株数に
    その executed_at より後の分割の比を掛けると、区間の全部の日で建てた株数の評価になる（#3346）。
    実際の株数（分割の日から増える）× 実際の値段（分割の日まで高い）と同じ値である。

    Returns:
        index に沿った評価額 Series（snapshots か index が空なら空 Series）。
        attrs[CLOSE_DAYS_ATTR] に、両方の実際の終値があった日を持つ（空 Series には無い）
    """
    if not snapshots or index.empty:
        return pd.Series(dtype=float)

    # 前の終値で埋める前に、TQQQ と短期債の両方に実際の終値があった日を残す（#3787）
    close_days = index[
        tqqq_prices.reindex(index).notna().to_numpy() & shy_prices.reindex(index).notna().to_numpy()
    ]
    close_days = _drop_unclosed_days(close_days, fetched_at)
    tqqq_aligned = tqqq_prices.reindex(index).ffill().bfill()
    shy_aligned = shy_prices.reindex(index).ffill().bfill()

    boundaries = [pd.Timestamp(s.executed_at).normalize() for s in snapshots]
    tqqq_qty = [s.tqqq_qty_after * _factor(tqqq_splits, s.executed_at) for s in snapshots]
    shy_qty = [s.shy_qty_after * _factor(shy_splits, s.executed_at) for s in snapshots]

    equity = pd.Series(index=index, dtype=float)
    for day in index:
        # day 時点で有効な最新のスナップショット（未来分は対象外）
        active = 0
        for i, boundary in enumerate(boundaries):
            if boundary <= day:
                active = i
            else:
                break
        equity[day] = (
            tqqq_qty[active] * tqqq_aligned[day]
            + shy_qty[active] * shy_aligned[day]
            + snapshots[active].cash_after
        )

    equity.attrs[CLOSE_DAYS_ATTR] = close_days
    return equity


def _load_price_series(
    market_data_port: MarketDataPort, symbol: str, start: pd.Timestamp, end: pd.Timestamp
) -> Optional[pd.Series]:
    """symbol の日次終値 Series を取得する（取得不能時 None）。"""
    try:
        df = market_data_port.get_stock_data(
            symbol, "us", start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")
        )
    except Exception as e:
        logger.warning("配分戦略: %s の価格取得失敗: %s", symbol, e)
        return None
    if df is None or df.empty or "Close" not in df.columns:
        return None
    series = df["Close"].copy()
    series.index = pd.to_datetime(series.index).tz_localize(None).normalize()
    return series


def get_allocation_equity_curve(market_data_port: MarketDataPort, days: int = 180) -> pd.Series:
    """配分戦略ペーパートレードの日次エクイティ系列を返す。

    Args:
        market_data_port: 価格取得に使うポート実装。BC(trading)はinfrastructure/
            他BCを直接importできないレイヤー規約のため、具象アダプタの生成と注入は
            呼び出し側(orchestration層)の責務とする。
        days: 評価対象の直近日数

    Returns:
        日次評価額 Series（スナップショットが1件も無い場合、価格か分割の記録が取れない場合、
        記録待ちの分割の段差がある場合は空 Series）
    """
    from config.settings import ALLOCATION_STRATEGY_BOND_SYMBOL, ALLOCATION_STRATEGY_TQQQ_SYMBOL

    snapshots = list_snapshots()
    if not snapshots:
        logger.info("配分戦略のスナップショットがないためエクイティ系列は空")
        return pd.Series(dtype=float)

    end = pd.Timestamp(datetime.now().date())
    first = pd.Timestamp(snapshots[0].executed_at).normalize()
    start = max(first, end - timedelta(days=days))
    index = pd.bdate_range(start=start, end=end)

    # 取得の前の時刻で引けを見る。取得の途中で引けをまたいでも、場中の足を終値に数えない（#3800）
    fetched_at = _utcnow()
    tqqq_prices = _load_price_series(market_data_port, ALLOCATION_STRATEGY_TQQQ_SYMBOL, start, end)
    shy_prices = _load_price_series(market_data_port, ALLOCATION_STRATEGY_BOND_SYMBOL, start, end)
    if tqqq_prices is None or shy_prices is None:
        logger.warning("配分戦略: 価格データ取得不能のためエクイティ系列は空")
        return pd.Series(dtype=float)

    # 株数を分割の比で直す。記録が取れない・記録待ちの段差があれば線を欠けにする（#3346）
    splits: dict[str, pd.Series] = {}
    for symbol, prices in (
        (ALLOCATION_STRATEGY_TQQQ_SYMBOL, tqqq_prices),
        (ALLOCATION_STRATEGY_BOND_SYMBOL, shy_prices),
    ):
        record = fetch_us_splits(market_data_port, symbol)
        if not isinstance(record, pd.Series):
            logger.warning("配分戦略: %s の分割の記録が取れないためエクイティ系列は空", symbol)
            return pd.Series(dtype=float)
        steps = unrecorded_steps(prices.sort_index().to_frame("Close"), record, first)
        if steps:
            logger.warning(
                "配分戦略: %s に記録待ちの分割の段差（日付と比=%s）があるためエクイティ系列は空",
                symbol,
                steps,
            )
            return pd.Series(dtype=float)
        splits[symbol] = record

    return build_allocation_equity_series(
        snapshots,
        tqqq_prices,
        shy_prices,
        index,
        tqqq_splits=splits[ALLOCATION_STRATEGY_TQQQ_SYMBOL],
        shy_splits=splits[ALLOCATION_STRATEGY_BOND_SYMBOL],
        fetched_at=fetched_at,
    )
