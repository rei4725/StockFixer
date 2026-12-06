"""
ペーパートレードの約定履歴から日次エクイティ（評価額）系列を再構成する。

paper_orders（status='filled'）を時系列に適用して現金残高と保有数量を復元し、
保有銘柄を日次終値でマークトゥマーケットして評価額を算出する。
終値の分からない保有日は、最後に分かる終値、それも無ければ約定の値段で評価する。

空売り（SHORT/SHORT_COVER）の建玉は負の株数として同じく時価で評価し、
売り代金を足した現金から返済の義務（株数 × 終値）を引く（#1163）。
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any, Callable, Optional, Sequence

import pandas as pd

from config.settings import PAPER_INITIAL_BALANCE
from src.trading.brokers.base import OrderSide
from src.trading.paper_cash_events import (
    Deposit,
    PaperCashEventsUnavailableError,
    SplitLoader,
    _split_factors,
    add_deposits_to_cash,
    deposits_between,
    first_deposit_day,
    load_cash_events,
    time_weighted_equity,
)
from src.trading.paper_drawdown import (
    BenchmarkCloseLoader,
    benchmark_closes,
    drawdown_fields,
)
from src.trading.paper_equity_loaders import (
    SplitFetchError,
    _default_price_loader,
    _default_split_loader,
    _load_filled_orders,
    recording_split_loader,
)
from src.trading.paper_weekly_backfill import (
    EXCESS_BASIS,
    EXPOSURE_DEPOSIT_BASIS,
    EXPOSURE_DEPOSIT_KEY,
    Notify,
    backfill_previous_weeks,
    has_deposit_in_week,
    week_name,
    write_week_file_unless_worse,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

# 現金増減の符号: BUY/SHORT_COVER は支出、SELL は収入。
# SHORT は売建の受け取り。
_CASH_SIGN = {
    int(OrderSide.BUY): -1,
    int(OrderSide.SELL): +1,
    int(OrderSide.SHORT): +1,
    int(OrderSide.SHORT_COVER): -1,
}
# 保有数量の増減。空売りの建玉は負の株数として時価で評価する（#1163）
_QTY_SIGN = {
    int(OrderSide.BUY): +1,
    int(OrderSide.SELL): -1,
    int(OrderSide.SHORT): -1,
    int(OrderSide.SHORT_COVER): +1,
}
# 週の成績で市場ごとに比べるベンチマーク（#812）
WEEKLY_BENCHMARKS = {"jp": "1306.T", "us": "^GSPC"}
# ベンチマークの起点の終値を base_day からさかのぼって探す営業日の数（年末年始や大型連休の休場をまたぐ幅）
_BENCHMARK_LOOKBACK_BDAYS = 10

BenchmarkFetcher = Callable[[str, str, str], dict[str, Any]]


def _capped_qty(
    side: int,
    qty: int,
    factor: float,
    key: tuple[str, str],
    long_qty: dict[tuple[str, str], float],
) -> float:
    """約定の株数を、SELL なら持ち分までで切って返し、買いの持ち分を数え直す（#1899）。

    replay_paper_cash・brokers/paper/fill.py と同じ決まり。持ち分を超える分は現金にも
    保有にも入れない。SELL 以外は株数をそのまま返す。持ち分は、paper_broker が分割で
    持ち分を直すのに合わせ、分割の比で直した株数（factor 倍）で数える（#899）。
    """
    held = long_qty.get(key, 0.0)
    if side == int(OrderSide.BUY):
        long_qty[key] = held + qty * factor
        return float(qty)
    if side == int(OrderSide.SELL):
        sell = min(float(qty), round(held / factor, 6))
        if sell < qty:
            logger.warning(
                "持ち分を超える SELL を持ち分までで評価: %s/%s (%d 株のうち %s 株)",
                key[0],
                key[1],
                qty,
                sell,
            )
        long_qty[key] = round(held - sell * factor, 6)
        return sell
    return float(qty)


def build_equity_series(
    orders: pd.DataFrame,
    price_loader: Callable[[str, str], Optional[pd.Series]],
    initial_balance: float,
    index: pd.DatetimeIndex,
    split_loader: Optional[SplitLoader] = None,
    deposits: Sequence[Deposit] = (),
) -> pd.Series:
    """約定履歴と価格ローダーから日次エクイティ系列を構成する（純粋ロジック）。

    Args:
        orders: market/symbol/side/qty/fill_price/filled_at 列を持つ約定 DataFrame
        price_loader: (market, symbol) -> 日次終値 Series（取得不能時 None）
        initial_balance: 初期資金
        index: 評価日付の DatetimeIndex（昇順・正規化済み）
        split_loader: (market, symbol) -> 分割の比の Series（無ければ None）。None なら直さない
        deposits: 入金の (日, 額)。その日から現金に足す（#2036）

    Returns:
        index に沿った評価額 Series
    """
    equity, _, _ = _build_equity_with_fallbacks(
        orders, price_loader, initial_balance, index, split_loader, deposits
    )
    return equity


def _build_equity_with_fallbacks(
    orders: pd.DataFrame,
    price_loader: Callable[[str, str], Optional[pd.Series]],
    initial_balance: float,
    index: pd.DatetimeIndex,
    split_loader: Optional[SplitLoader] = None,
    deposits: Sequence[Deposit] = (),
) -> tuple[pd.Series, dict[tuple[str, str], pd.DatetimeIndex], list[tuple[str, str]]]:
    """評価額 Series と、約定の値段で評価した (market, symbol) ごとの日付と、
    最後の日に保有しているのにその日以降の終値が無い (market, symbol) を返す。"""
    equity, _, fallbacks, missing = _build_equity_parts(
        orders, price_loader, initial_balance, index, split_loader, deposits
    )
    return equity, fallbacks, missing


def _build_equity_parts(
    orders: pd.DataFrame,
    price_loader: Callable[[str, str], Optional[pd.Series]],
    initial_balance: float,
    index: pd.DatetimeIndex,
    split_loader: Optional[SplitLoader] = None,
    deposits: Sequence[Deposit] = (),
) -> tuple[pd.Series, pd.Series, dict[tuple[str, str], pd.DatetimeIndex], list[tuple[str, str]]]:
    """評価額 Series、保有の時価の絶対値の合計 Series（#1792）、約定の値段で評価した
    (market, symbol) ごとの日付、最後の日に終値が無い保有の (market, symbol) を返す。

    保有日の値段は、その日までの最後の終値（過去の方向にだけ埋めた値）で評価する。
    終値が1つも分からない保有日は、0円にせず、その日までの最後の約定の値段で評価する（#850）。
    分割より前の約定の株数と値段は、分割の比で終値と同じ水準に直して評価する（#899）。
    現金は株数×値段で変わらないため直さない。
    """
    if index.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float), {}, []

    work = orders.copy()
    work["filled_at"] = pd.to_datetime(work["filled_at"]).dt.tz_localize(None)
    # 持ち分で SELL を切るため、日に丸める前の時刻の順にたどる（#1899）
    work = work.sort_values("filled_at", kind="stable")
    work["filled_at"] = work["filled_at"].dt.normalize()

    # 日次の現金増減と銘柄別数量増減を dict に集計してから Series 化する
    cash_events: dict[pd.Timestamp, float] = {}
    qty_events: dict[tuple[str, str], dict[pd.Timestamp, float]] = {}
    fill_price_events: dict[tuple[str, str], dict[pd.Timestamp, float]] = {}
    split_factors: dict[tuple[str, str], Callable[[pd.Timestamp], float]] = {}
    long_qty: dict[tuple[str, str], float] = {}

    for _, row in work.iterrows():
        side = int(row["side"])
        day = pd.Timestamp(row["filled_at"])
        fill_day = day
        if day > index[-1]:
            continue
        # index 開始前の約定は初日に寄せて累積に反映する
        if day < index[0]:
            day = index[0]
        # 直近の評価日（営業日）に丸める
        pos = int(index.searchsorted(day))
        if pos >= len(index):
            continue
        day = index[pos]

        if side not in _QTY_SIGN:
            continue
        key = (str(row["market"]), str(row["symbol"]))
        if key not in split_factors:
            try:
                splits = split_loader(*key) if split_loader is not None else None
            except SplitFetchError:
                # 評価額の曲線は止めず直さずに評価する。週の成績は欠けにする（#2702）
                logger.warning("分割の記録が取れないため直さずに評価: %s/%s", *key, exc_info=True)
                splits = None
            split_factors[key] = _split_factors(splits)
        factor = split_factors[key](fill_day)
        qty = _capped_qty(side, int(row["qty"]), factor, key, long_qty)
        amount = float(row["fill_price"]) * qty
        cash_events[day] = cash_events.get(day, 0.0) + _CASH_SIGN[side] * amount

        bucket = qty_events.setdefault(key, {})
        bucket[day] = bucket.get(day, 0.0) + _QTY_SIGN[side] * qty * factor
        fill_price_events.setdefault(key, {})[day] = float(row["fill_price"]) / factor

    add_deposits_to_cash(cash_events, deposits, index)
    cash_delta = pd.Series(cash_events, dtype=float).reindex(index, fill_value=0.0)
    cash = initial_balance + cash_delta.cumsum()
    equity = cash.copy()
    gross = pd.Series(0.0, index=index)
    fallbacks: dict[tuple[str, str], pd.DatetimeIndex] = {}
    missing_last_close: list[tuple[str, str]] = []

    for (market, symbol), bucket in qty_events.items():
        # 分割の比で直した株数の小数の誤差で、売り切った保有が残らないよう丸める
        holdings = pd.Series(bucket, dtype=float).reindex(index, fill_value=0.0).cumsum().round(6)
        if (holdings == 0).all():
            continue
        prices = price_loader(market, symbol)
        if prices is None or prices.empty:
            aligned = pd.Series(float("nan"), index=index)
        else:
            prices = prices.sort_index()
            aligned = prices.reindex(prices.index.union(index)).ffill().reindex(index)
        # 最後の日（祝日なら次の営業日）の終値がまだ無い保有は、評価が古い終値のままになる
        if holdings.iloc[-1] != 0 and (
            prices is None or prices.empty or prices.index.max() < index[-1]
        ):
            missing_last_close.append((market, symbol))
        held = holdings != 0
        missing = held & aligned.isna()
        if missing.any():
            fill_prices = pd.Series(fill_price_events[(market, symbol)], dtype=float)
            aligned = aligned.fillna(fill_prices.reindex(index).ffill())
            fallbacks[(market, symbol)] = index[missing]
            logger.warning(
                "終値が分からない保有日を約定の値段で評価: %s/%s (%d 日)",
                market,
                symbol,
                int(missing.sum()),
            )
        value = (holdings * aligned).where(held, 0.0)
        equity += value
        gross += value.abs()

    return equity, gross, fallbacks, missing_last_close


def _weekly_exposure(
    equity: pd.Series,
    gross: pd.Series,
    base_day: pd.Timestamp,
    week_end: pd.Timestamp,
    deposits: Sequence[Deposit] = (),
) -> Optional[float]:
    """週の各営業日の前日の引けの、保有の時価の絶対値の合計 ÷ 評価額 の平均を返す（#1792）。

    月曜の前日は前週の最終営業日。評価額が 0 以下の日は数えず、数える日が無ければ None。
    週の騰落率と元手をそろえ、まだ入っていない週の終わりまでの入金を評価額に足す（#2177）。
    """
    days = (equity.index >= base_day) & (equity.index < week_end)
    value = equity[days]
    value = value + [deposits_between(deposits, day, week_end) for day in value.index]
    valid = value > 0
    if not valid.any():
        return None
    return float((gross[days][valid] / value[valid]).mean())


def get_paper_equity_curve(days: int = 180) -> pd.Series:
    """ペーパートレードの日次エクイティ系列を返す。

    Args:
        days: 評価対象の直近日数

    Returns:
        日次評価額 Series（約定が1件もない場合は空 Series）
    """
    orders = _load_filled_orders()
    if orders.empty:
        logger.info("約定済みペーパー注文がないためエクイティ系列は空")
        return pd.Series(dtype=float)

    end = pd.Timestamp(datetime.now().date())
    first_fill = pd.to_datetime(orders["filled_at"]).min().normalize()
    start = max(first_fill, end - timedelta(days=days))
    index = pd.bdate_range(start=start, end=end)

    return build_equity_series(
        orders,
        _default_price_loader,
        float(PAPER_INITIAL_BALANCE),
        index,
        split_loader=_default_split_loader,
        # 読めない回は投げ、元手100万円の曲線を出さない（#2416）
        deposits=load_cash_events(raise_on_error=True),
    )


def _fetch_benchmark_return(
    fetcher: BenchmarkFetcher, ticker: str, base_day: pd.Timestamp, end: str
) -> Optional[float]:
    """base_day 以前の最後の終値から end の前日までのベンチマークの騰落率を返す。

    紙の売買の評価額は base_day が休場なら前の営業日の終値で評価するため、ベンチマークも
    同じ日の終値を起点にする（#1076）。fetcher は start より後の最初の行を起点にするので、
    返った起点の日が start と一致するまで営業日を1日ずつさかのぼる。
    取得できなければ None（週の道は止めない）。
    """
    for back in range(_BENCHMARK_LOOKBACK_BDAYS + 1):
        start = (base_day - pd.offsets.BDay(back)).date().isoformat()
        try:
            result = fetcher(ticker, start, end)
        except Exception:
            logger.warning("ベンチマーク取得失敗のため null にする: %s", ticker, exc_info=True)
            return None
        value = result.get("total_return")
        if value is None:
            # 取得が空・行が2つ未満・取得の形の誤りは、fetcher が None を返すだけなので理由を残す（#919）
            logger.warning(
                "ベンチマークの騰落率が取れないため null にする: %s (%s〜%s の前日まで)",
                ticker,
                start,
                end,
            )
            return None
        first_day = result.get("start")
        if first_day is None or pd.Timestamp(first_day) <= pd.Timestamp(start):
            return float(value)
    logger.warning(
        "ベンチマークの起点の終値が %s 以前に見つからないため null にする: %s",
        base_day.date().isoformat(),
        ticker,
    )
    return None


def compute_weekly_results(
    orders: pd.DataFrame,
    price_loader: Callable[[str, str], Optional[pd.Series]],
    initial_balance: float,
    as_of: date,
    benchmark_fetcher: BenchmarkFetcher,
    split_loader: Optional[SplitLoader] = None,
    deposits: Sequence[Deposit] = (),
    benchmark_close_loader: Optional[BenchmarkCloseLoader] = None,
) -> dict[str, Any]:
    """as_of より前に終わった直近の ISO 週（月〜金）の、市場ごとの紙の売買の成績を返す（純粋ロジック）。

    始まりからの最大の落ち込みと Calmar の欄は paper_drawdown.drawdown_fields（#2209）。
    評価額は入金の段差を外し、ベンチマークは benchmark_close_loader の終値で同じ日に並べる。

    as_of は日本時間の日付。金曜の当日はその週の引けがまだのため、前の週を対象にする（#919）。
    週の騰落率は前週の最終営業日の評価額から対象の週の金曜の評価額まで。
    ベンチマークも同じ期間（前週の最終営業日の終値 → 対象の週の終値）で比べる。

    Returns:
        {"week", "start", "end", "markets": {market: {weekly_return, benchmark_ticker,
        benchmark_return, excess_return, fills, valued_at_fill_price, partial_week,
        missing_week_end_close}}}。取れない値は None。
        valued_at_fill_price は、週の中に終値が分からず約定の値段で評価した日がある銘柄。
        missing_week_end_close は、週の終わりに保有しているのに金曜以降の終値がまだ無い銘柄で、
        1つでもあれば partial_week を true にする（週の終わりの評価が古い終値のままの部分の週）
        exposure は週の投資比率、excess_return は weekly_return − exposure × benchmark_return、
        excess_return_unscaled は全額のベンチマークとの差、excess_basis は計算の印（#1792）。
        入金のある週だけ、投資比率を入金後の元手で割った印 exposure_deposit_basis を足す（#2177）
        split_fetch_failed は、週に持つのに分割の記録が取れない銘柄。あれば騰落率・投資比率・
        落ち込みを null にして欠けとする（#2702）
    """
    day = pd.Timestamp(as_of)
    # 直前の金曜（as_of が金曜なら1週前）
    week_end = day - pd.Timedelta(days=(day.weekday() - 4) % 7 or 7)
    week_start = week_end - pd.Timedelta(days=4)
    base_day = week_start - pd.offsets.BDay(1)

    work = orders.copy()
    if not work.empty:
        work["filled_at"] = pd.to_datetime(work["filled_at"]).dt.tz_localize(None).dt.normalize()

    markets: dict[str, dict[str, Any]] = {}
    for market, ticker in WEEKLY_BENCHMARKS.items():
        market_orders = work[work["market"] == market] if not work.empty else work
        fills = 0
        weekly_return: Optional[float] = 0.0
        exposure: Optional[float] = 0.0
        valued_at_fill_price: list[str] = []
        missing_week_end_close: list[str] = []
        curve: Optional[pd.Series] = None
        split_failed: list[str] = []
        if not market_orders.empty:
            in_week = market_orders["filled_at"].between(week_start, week_end)
            fills = int(in_week.sum())
            first_fill = market_orders["filled_at"].min()
            index = pd.bdate_range(start=min(first_fill, base_day), end=week_end)
            failed: list[str] = []
            equity, gross, fallbacks, missing = _build_equity_parts(
                market_orders,
                price_loader,
                initial_balance,
                index,
                recording_split_loader(split_loader, failed),
                deposits,
            )
            exposure = _weekly_exposure(equity, gross, base_day, week_end, deposits)
            valued_at_fill_price = sorted(
                symbol
                for (_, symbol), days in fallbacks.items()
                if ((days >= base_day) & (days <= week_end)).any()
            )
            missing_week_end_close = sorted(symbol for _, symbol in missing)
            if missing_week_end_close:
                logger.warning(
                    "週の終わり %s の終値がまだ無い保有があるため部分の週として書く: %s %s",
                    week_end.date().isoformat(),
                    market,
                    missing_week_end_close,
                )
            # 週の中の入金は利益に数えないよう基準の評価額に足す（#1877）
            base_value = float(equity.loc[base_day]) + deposits_between(
                deposits, base_day, week_end
            )
            end_value = float(equity.loc[week_end])
            weekly_return = end_value / base_value - 1 if base_value else None
            curve = time_weighted_equity(equity, deposits)
            split_failed = _held_in_week(market_orders, failed, base_day, week_end)
            if split_failed:
                # 分割の比の段差を含むおそれがあるため欠けとして書き、次の見直しで取り直す（#2702）
                logger.warning(
                    "分割の記録が取れない保有があるため週の成績を欠けにする: %s %s",
                    market,
                    split_failed,
                )
                weekly_return = exposure = curve = None

        benchmark_return = _fetch_benchmark_return(
            benchmark_fetcher,
            ticker,
            base_day,
            (week_end + pd.Timedelta(days=1)).date().isoformat(),
        )
        excess_unscaled = (
            None
            if weekly_return is None or benchmark_return is None
            else weekly_return - benchmark_return
        )
        # 現金の分はベンチマークに乗らないため、投資比率の分だけのベンチマークと比べる（#1792）
        excess_return = (
            None
            if weekly_return is None or benchmark_return is None or exposure is None
            else weekly_return - exposure * benchmark_return
        )
        markets[market] = {
            "weekly_return": None if weekly_return is None else round(weekly_return, 6),
            "benchmark_ticker": ticker,
            "benchmark_return": benchmark_return,
            "excess_return": None if excess_return is None else round(excess_return, 6),
            "excess_return_unscaled": (
                None if excess_unscaled is None else round(excess_unscaled, 6)
            ),
            "exposure": None if exposure is None else round(exposure, 6),
            "excess_basis": EXCESS_BASIS,
            "fills": fills,
            "valued_at_fill_price": valued_at_fill_price,
            "partial_week": bool(missing_week_end_close),
            "missing_week_end_close": missing_week_end_close,
            "split_fetch_failed": split_failed,
            **drawdown_fields(
                curve,
                (
                    None
                    if curve is None
                    else benchmark_closes(benchmark_close_loader, ticker, curve.index)
                ),
            ),
        }

    result: dict[str, Any] = {
        "week": week_name(week_end),
        "start": week_start.date().isoformat(),
        "end": week_end.date().isoformat(),
        # 元手に週の終わりまでの入金を足した額（#1877）
        "initial_balance": float(initial_balance) + deposits_between(deposits, None, week_end),
        "markets": markets,
    }
    if has_deposit_in_week(week_end.date(), _deposit_days(deposits)):
        result[EXPOSURE_DEPOSIT_KEY] = EXPOSURE_DEPOSIT_BASIS
    return result


def _held_in_week(
    orders: pd.DataFrame, symbols: Sequence[str], base_day: pd.Timestamp, week_end: pd.Timestamp
) -> list[str]:
    """symbols のうち、base_day の引けで持つか、週の中に約定のある銘柄を返す（#2702）。

    売り切った後の銘柄（上場廃止で取得が空のままの銘柄など）で、週を欠けにし続けない。
    """
    held: list[str] = []
    for symbol in sorted(set(symbols)):
        rows = orders[orders["symbol"].astype(str) == symbol]
        before = rows[rows["filled_at"] <= base_day]
        net = sum(
            _QTY_SIGN.get(int(side), 0) * int(qty)
            for side, qty in zip(before["side"], before["qty"])
        )
        if net != 0 or rows["filled_at"].between(base_day, week_end).any():
            held.append(symbol)
    return held


def _deposit_days(deposits: Sequence[Deposit]) -> list[date]:
    """入金の日の一覧を返す。"""
    return [pd.Timestamp(day).date() for day, _ in deposits]


def write_paper_weekly_results(
    as_of: date,
    benchmark_fetcher: BenchmarkFetcher,
    output_dir: str,
    notify: Optional[Notify] = None,
    benchmark_close_loader: Optional[BenchmarkCloseLoader] = None,
) -> Optional[str]:
    """紙の売買の週の成績を output_dir/YYYY-Www.json に書き、そのパスを返す。

    今のファイルより欠けが増えるときは書かずに元のまま残す（#1804）。
    書いた後に前の3週を見直す（#1695）。見直しの失敗はこの関数の外へ出さない。
    約定が1件もない場合は書かずに None を返す。

    Args:
        as_of: 日本時間の日付。直前に終わった週を対象にする
        benchmark_fetcher: ベンチマークの騰落率の取得
        output_dir: 週のファイルの置き場
        notify: 見直しても欠けが残る週の知らせを送り、送れたかを返す関数
        benchmark_close_loader: ベンチマークの日次の終値の取得（#2209）。None なら落ち込みの欄を null
    """
    orders = _load_filled_orders()
    if orders.empty:
        logger.info("約定済みペーパー注文がないため週の成績は書かない")
        return None
    try:
        deposits = load_cash_events(raise_on_error=True)
    except PaperCashEventsUnavailableError:
        # 入金なしで計算すると騰落率と超過が約10倍の値で欠け無しに書かれるため書かない（#2416）
        logger.error(
            "紙の口座の入金の出来事が読めないため週の成績を書かず前の週も見直さない", exc_info=True
        )
        return None
    switch_day = first_deposit_day(deposits)

    def compute_week(day: date) -> dict[str, Any]:
        return compute_weekly_results(
            orders,
            _default_price_loader,
            float(PAPER_INITIAL_BALANCE),
            day,
            benchmark_fetcher,
            split_loader=_default_split_loader,
            deposits=deposits,
            benchmark_close_loader=benchmark_close_loader,
        )

    result = compute_week(as_of)
    path, _ = write_week_file_unless_worse(output_dir, result)
    backfill_previous_weeks(
        date.fromisoformat(result["end"]),
        compute_week,
        output_dir,
        notify,
        frozen_before=None if switch_day is None else switch_day.date(),
        deposit_days=_deposit_days(deposits),
        base_balance=float(PAPER_INITIAL_BALANCE),
    )
    return path
