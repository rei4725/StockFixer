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
from src.domain.business_days import (
    count_business_days_behind,
    count_us_business_days_behind,
)
from src.domain.ports import MarketDataPort
from src.trading.paper_cash_events import (
    Deposit,
    PaperCashEventsUnavailableError,
    SplitLoader,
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
    _default_price_loader,
    _default_split_loader,
    _load_filled_orders,
    recording_split_loader,
)
from src.trading.paper_equity_series import _build_equity_parts, build_equity_series
from src.trading.paper_split_holdings import (
    _caching_price_loader,
    _held_in_week,
    _pending_split_held,
    _with_closes,
)
from src.trading.paper_weekly_allocation import (
    ALLOCATION_KEY,
    CORES_KEY,
    allocation_week,
    fill_allocation_weeks,
    load_allocation_core,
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
from src.trading.paper_weekly_code_version import paper_weekly_code_version, with_code_version
from src.trading.paper_weekly_regime import (
    BENCHMARK_CURRENCY_KEY,
    CORE_SOURCE,
    CORE_SOURCE_KEY,
    USD,
    RegimeCoreSeries,
    RegimeCoreWeek,
    benchmark_in_core_currency,
    drop_unread_core_mark,
    fill_us_core_weeks,
    load_regime_core,
    regime_core_week,
    rewrite_us_core_weeks_in_jpy,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

# 週の成績で市場ごとに比べるベンチマーク（#812）
WEEKLY_BENCHMARKS = {"jp": "1306.T", "us": "^GSPC"}
# ベンチマークの起点の終値を base_day からさかのぼって探す営業日の数（年末年始や大型連休の休場をまたぐ幅）
_BENCHMARK_LOOKBACK_BDAYS = 10

BenchmarkFetcher = Callable[[str, str, str], dict[str, Any]]


def _daily_exposure(
    equity: pd.Series,
    gross: pd.Series,
    base_day: pd.Timestamp,
    week_end: pd.Timestamp,
    deposits: Sequence[Deposit] = (),
) -> pd.Series:
    """週の各営業日の前日の引けの、保有の時価の絶対値の合計 ÷ 評価額 を日ごとに返す（#1792）。

    月曜の前日は前週の最終営業日。評価額が 0 以下の日は数えない。
    週の騰落率と元手をそろえ、まだ入っていない週の終わりまでの入金を評価額に足す（#2177）。
    """
    days = (equity.index >= base_day) & (equity.index < week_end)
    value = equity[days]
    value = value + [deposits_between(deposits, day, week_end) for day in value.index]
    valid = value > 0
    return gross[days][valid] / value[valid]


def _weekly_exposure(
    equity: pd.Series,
    gross: pd.Series,
    base_day: pd.Timestamp,
    week_end: pd.Timestamp,
    deposits: Sequence[Deposit] = (),
) -> Optional[float]:
    """日ごとの投資比率の週の平均を返す。数える日が無ければ None（#1792）。"""
    ratio = _daily_exposure(equity, gross, base_day, week_end, deposits)
    return float(ratio.mean()) if not ratio.empty else None


def _weekly_max_exposure(
    equity: pd.Series,
    gross: pd.Series,
    base_day: pd.Timestamp,
    week_end: pd.Timestamp,
    deposits: Sequence[Deposit] = (),
) -> Optional[float]:
    """日ごとの投資比率の週の最大を返す。数える日が無ければ None（#3176）。"""
    ratio = _daily_exposure(equity, gross, base_day, week_end, deposits)
    return float(ratio.max()) if not ratio.empty else None


def get_paper_equity_curve(days: int = 180) -> pd.Series:
    """ペーパートレードの日次エクイティ系列を返す。

    Args:
        days: 評価対象の直近日数

    Returns:
        日次評価額 Series（約定が1件もない場合は空 Series）。
        系列の期間に持った銘柄の生の終値に記録待ちの分割の比の段差があれば、偽の下げを
        図と CSV に残さないよう空 Series を返す（#3318、判定は週の成績と同じ #3302）。
        系列の期間に持ち終値を読めた銘柄の分割の記録が取れないときも、空 Series を返す（#3587）
    """
    orders = _load_filled_orders()
    if orders.empty:
        logger.info("約定済みペーパー注文がないためエクイティ系列は空")
        return pd.Series(dtype=float)

    end = pd.Timestamp(datetime.now().date())
    first_fill = pd.to_datetime(orders["filled_at"]).min().normalize()
    start = max(first_fill, end - timedelta(days=days))
    index = pd.bdate_range(start=start, end=end)

    loaded: dict[tuple[str, str], Optional[pd.Series]] = {}
    failed: list[str] = []
    equity = build_equity_series(
        orders,
        _caching_price_loader(_default_price_loader, loaded),
        float(PAPER_INITIAL_BALANCE),
        index,
        split_loader=recording_split_loader(_default_split_loader, failed),
        # 読めない回は投げ、元手100万円の曲線を出さない（#2416）
        deposits=load_cash_events(raise_on_error=True),
    )
    if equity.empty:
        return equity
    work = orders.copy()
    work["filled_at"] = pd.to_datetime(work["filled_at"]).dt.tz_localize(None).dt.normalize()
    split_failed = _with_closes(
        work, loaded, _held_in_week(work, failed, equity.index[0], equity.index[-1])
    )
    if split_failed:
        # 直さない株数 × 調整済みの終値で偽の下げが入るため描かない（#3587）
        logger.warning(
            "分割の記録が取れない保有があるためエクイティ系列を空にする: %s", split_failed
        )
        return pd.Series(dtype=float)
    pending = _pending_split_held(work, loaded, (), equity.index[0], equity.index[-1])
    if pending:
        logger.warning(
            "記録待ちの分割の段差を含む保有があるためエクイティ系列を空にする: %s", pending
        )
        return pd.Series(dtype=float)
    return equity


def _reaches_week_end(result: dict[str, Any], end: str, market: Optional[str]) -> bool:
    """取得の終わりの日が、end の前日以前の最後の営業日に届いていれば True（#3786）。

    us は米国の休場日、jp は東証の休場日、ほかは土日だけを除いて数える。
    結果に終わりの日が無ければ確かめず True。
    """
    last_day = result.get("end")
    if last_day is None:
        return True
    week_end = pd.Timestamp(end).date() - timedelta(days=1)
    last = pd.Timestamp(last_day).date()
    if market == "us":
        behind = count_us_business_days_behind(last, week_end)
    else:
        behind = count_business_days_behind(last, week_end, market)
    if behind == 0:
        return True
    logger.warning(
        "ベンチマークの終わりの日 %s が週の終わり %s の最後の営業日に届かないため null にする: %s",
        last.isoformat(),
        week_end.isoformat(),
        result.get("ticker"),
    )
    return False


def _fetch_benchmark_return(
    fetcher: BenchmarkFetcher,
    ticker: str,
    base_day: pd.Timestamp,
    end: str,
    market: Optional[str] = None,
) -> Optional[float]:
    """base_day 以前の最後の終値から end の前日までのベンチマークの騰落率を返す。

    紙の売買の評価額は base_day が休場なら前の営業日の終値で評価するため、ベンチマークも
    同じ日の終値を起点にする（#1076）。fetcher は start より後の最初の行を起点にするので、
    返った起点の日が start と一致するまで営業日を1日ずつさかのぼる。
    取得できなければ None（週の道は止めない）。
    取得の終わりの日が market の暦で週の最後の営業日より前なら、評価額と期間がずれるため
    None にし、超過を欠けにする（#3786）。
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
            return float(value) if _reaches_week_end(result, end, market) else None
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
    regime_core: Optional[RegimeCoreSeries] = None,
    allocation_core: Optional[RegimeCoreSeries] = None,
) -> dict[str, Any]:
    """as_of より前に終わった直近の ISO 週（月〜金）の、市場ごとの紙の売買の成績を返す（純粋ロジック）。

    us に約定が無く regime_core があれば、us は核の regime の紙の評価額で書き、
    us の行の core_source に印を書く（#3648）。allocation_core があれば、核の allocation の
    行を markets と並ぶ cores.allocation に書く（#3660）。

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
        exposure は週の投資比率の平均、max_exposure は日ごとの投資比率の週の最大（#3176）、
        excess_return は weekly_return − exposure × benchmark_return、
        excess_return_unscaled は全額のベンチマークとの差、excess_basis は計算の印（#1792）。
        入金のある週だけ、投資比率を入金後の元手で割った印 exposure_deposit_basis を足す（#2177）
        split_fetch_failed は、週に持つのに分割の記録が取れない銘柄。あれば騰落率・投資比率・
        落ち込みを null にして欠けとする（#2702）。
        pending_split_step は、週に持つのに生の終値に記録待ちの分割の比の段差がある銘柄。
        あれば同じく欠けとする（#3302）
        us の行の benchmark_currency は、比べる指数の騰落と落ち込みを測った通貨。核の週は
        ドル円で円に直した JPY、ドル円の無い核の週と約定の週は USD（#3710）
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
        max_exposure: Optional[float] = 0.0
        valued_at_fill_price: list[str] = []
        missing_week_end_close: list[str] = []
        curve: Optional[pd.Series] = None
        split_failed: list[str] = []
        pending_split: list[str] = []
        if not market_orders.empty:
            in_week = market_orders["filled_at"].between(week_start, week_end)
            fills = int(in_week.sum())
            first_fill = market_orders["filled_at"].min()
            index = pd.bdate_range(start=min(first_fill, base_day), end=week_end)
            failed: list[str] = []
            loaded: dict[tuple[str, str], Optional[pd.Series]] = {}
            equity, gross, fallbacks, missing = _build_equity_parts(
                market_orders,
                _caching_price_loader(price_loader, loaded),
                initial_balance,
                index,
                recording_split_loader(split_loader, failed),
                deposits,
            )
            exposure = _weekly_exposure(equity, gross, base_day, week_end, deposits)
            max_exposure = _weekly_max_exposure(equity, gross, base_day, week_end, deposits)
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
                weekly_return = exposure = max_exposure = curve = None
            pending_split = _pending_split_held(
                market_orders, loaded, split_failed, base_day, week_end
            )
            if pending_split:
                # 記録待ちの分割の比の段差で偽の騰落が入るため欠けとして書き、記録が届いた後の
                # 見直しで計算し直す（#3302）
                logger.warning(
                    "記録待ちの分割の段差を含む保有があるため週の成績を欠けにする: %s %s",
                    market,
                    pending_split,
                )
                weekly_return = exposure = max_exposure = curve = None

        core_source: Optional[str] = None
        core: Optional[RegimeCoreWeek] = None
        # 週の終わりより後の約定は数えず、後から入った約定で前の週の核の行を消さない（#3703）
        filled_by_week_end = not market_orders.empty and bool(
            (market_orders["filled_at"] <= week_end).any()
        )
        if market == "us" and not filled_by_week_end and regime_core is not None:
            core = regime_core_week(regime_core, base_day, week_start, week_end)
            if core is not None:
                weekly_return, exposure, max_exposure = (
                    core.weekly_return,
                    core.exposure,
                    core.max_exposure,
                )
                fills, curve, core_source = core.fills, core.curve, CORE_SOURCE

        benchmark_return = _fetch_benchmark_return(
            benchmark_fetcher,
            ticker,
            base_day,
            (week_end + pd.Timedelta(days=1)).date().isoformat(),
            market,
        )
        bench_closes = (
            None if curve is None else benchmark_closes(benchmark_close_loader, ticker, curve.index)
        )
        currency = USD
        if core is not None:
            # 核の評価額は円なので、比べる指数もドル円で円に直す（#3710）
            benchmark_return, bench_closes, currency = benchmark_in_core_currency(
                core, benchmark_return, bench_closes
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
            "max_exposure": None if max_exposure is None else round(max_exposure, 6),
            "excess_basis": EXCESS_BASIS,
            "fills": fills,
            "valued_at_fill_price": valued_at_fill_price,
            "partial_week": bool(missing_week_end_close),
            "missing_week_end_close": missing_week_end_close,
            "split_fetch_failed": split_failed,
            "pending_split_step": pending_split,
            **drawdown_fields(curve, bench_closes),
        }
        if market == "us":
            markets[market][CORE_SOURCE_KEY] = core_source
            markets[market][BENCHMARK_CURRENCY_KEY] = currency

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
    if allocation_core is not None:
        row = allocation_week(
            allocation_core, base_day, week_start, week_end, benchmark_close_loader
        )
        result[CORES_KEY] = {ALLOCATION_KEY: row}
    return result


def _deposit_days(deposits: Sequence[Deposit]) -> list[date]:
    """入金の日の一覧を返す。"""
    return [pd.Timestamp(day).date() for day, _ in deposits]


def write_paper_weekly_results(
    as_of: date,
    benchmark_fetcher: BenchmarkFetcher,
    output_dir: str,
    notify: Optional[Notify] = None,
    benchmark_close_loader: Optional[BenchmarkCloseLoader] = None,
    market_data_port: Optional[MarketDataPort] = None,
) -> Optional[str]:
    """紙の売買の週の成績を output_dir/YYYY-Www.json に書き、そのパスを返す。

    今のファイルより欠けが増えるときは書かずに元のまま残す（#1804）。
    書いた後に前の3週を見直す（#1695）。見直しの失敗はこの関数の外へ出さない。
    約定が1件もない場合は書かずに None を返す。
    計算した行ごとに、計算したコードの版 code_version を書く（#3936）。

    Args:
        as_of: 日本時間の日付。直前に終わった週を対象にする
        benchmark_fetcher: ベンチマークの騰落率の取得
        output_dir: 週のファイルの置き場
        notify: 見直しても欠けが残る週の知らせを送り、送れたかを返す関数
        benchmark_close_loader: ベンチマークの日次の終値の取得（#2209）。None なら落ち込みの欄を null
        market_data_port: allocation の評価額の終値の取得（#3660）。None なら allocation を載せない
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
    regime_core = load_regime_core()
    allocation_core = None if market_data_port is None else load_allocation_core(market_data_port)
    code_version = paper_weekly_code_version()

    def compute_week(day: date) -> dict[str, Any]:
        result = compute_weekly_results(
            orders,
            _default_price_loader,
            float(PAPER_INITIAL_BALANCE),
            day,
            benchmark_fetcher,
            split_loader=_default_split_loader,
            deposits=deposits,
            benchmark_close_loader=benchmark_close_loader,
            regime_core=regime_core,
            allocation_core=allocation_core,
        )
        # 読めない回は us の印を書かず、核の行を残して次に読めた回に埋め直す（#3669）
        return with_code_version(drop_unread_core_mark(result, regime_core), code_version)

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
    if regime_core is not None:
        # 印の無い過去の週の us を核の評価額で埋める（#3648）
        fill_us_core_weeks(output_dir, compute_week)
        # ドルの指数と比べて書いた古い核の週を円の比べに書き直す（#3730）
        rewrite_us_core_weeks_in_jpy(output_dir, compute_week)
    if allocation_core is not None:
        # 印の無い過去の週に allocation の行だけを足す（#3660）
        fill_allocation_weeks(output_dir, compute_week)
    return path
