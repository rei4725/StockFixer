"""レジームレバレッジ戦略(TQQQ/短期債と同様の自己完結モジュール)の判定ロジック。

STRATEGY.md 7章の週次(レジーム転換・新規エントリー)・日次(初期損切り・マージンコール)
判定を実装する。バックテスト(trading-strategy/backtest/backtest_regime_leverage.py)と
同じ計算式を使う。
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, timedelta
from typing import Optional

import pandas as pd

from config.settings import (
    REGIME_LEVERAGE_INITIAL_STOP_ATR_MULT,
    REGIME_LEVERAGE_INTEREST_ANNUAL,
    REGIME_LEVERAGE_MARGIN_MAINTENANCE,
    REGIME_LEVERAGE_RATIO,
    REGIME_LEVERAGE_SLIPPAGE_PCT,
)
from src.domain.ports import MarketDataPort

# 米国の引けのタイムゾーンと時刻は bar_calendar だけが表から読んで持つ（#2121・#2181・#3207）
from src.trading.regime_leverage_strategy.bar_calendar import (
    _as_aware,
    _bar_close_at,
    _last_bar_date,
    _latest_expected_bar_date,
    _missing_business_days,
    _us_business_days_behind,
    _weekdays_behind,
    select_unchecked_closed_bars,
)
from src.trading.regime_leverage_strategy.bar_fx import usdjpy_at_bar
from src.trading.regime_leverage_strategy.decision_builders import (
    _cash_preserved_noop,
    _closed_position_decision,
    _held_position_noop,
)
from src.trading.regime_leverage_strategy.indicators import build_weekly_frame
from src.trading.regime_leverage_strategy.partial_bar import partial_bar_volume_ratio
from src.trading.regime_leverage_strategy.repository import (
    get_last_daily_check_at,
    get_latest_snapshot,
    insert_snapshot,
)
from src.trading.regime_leverage_strategy.split_adjust import (
    keep_entry_units,
    split_adjusted_snapshot,
)
from src.trading.regime_leverage_strategy.types import (
    RegimeLeverageDecision,
    RegimeLeverageSnapshot,
)
from src.utils.japan_time import JAPAN_TIMEZONE
from src.utils.logger import get_logger

logger = get_logger(__name__)

# 米国株信用の手数料(trading-strategy/backtest.pyのCOMMISSION_PCT["USD"]と同じ値)
_COMMISSION_PCT_USD = 0.0033
_COMMISSION_CAP_USD = 16.5

_JST = JAPAN_TIMEZONE
# ドル円の最後の足の、引けたはずの SPY の足の日からの遅れの許容(平日の数。#1621)
_USDJPY_MAX_WEEKDAYS_BEHIND = 1
# 日次の回で、足がこの営業日数だけ古いと投げる(1営業日の遅れは次の回に任せる。#1620)
_DAILY_STALE_BUSINESS_DAYS = 2
# 判定の日足を取る暦日の日数(200日線は営業日で200本要るので、十分な余裕を持って取る)
SPY_DAILY_LOOKBACK_DAYS = 400


def _jst_date(dt: datetime) -> date:
    """JST の日付を返す(保有日数は JST の日付の差で数える)。"""
    return _as_aware(dt).astimezone(_JST).date()


def _calc_commission_usd(notional_usd: float) -> float:
    return min(notional_usd * _COMMISSION_PCT_USD, _COMMISSION_CAP_USD)


def compute_equity_now(
    snapshot: RegimeLeverageSnapshot, current_price_jpy: float, now: datetime
) -> float:
    """保有中ポジションの現在評価額(円)を再計算する。

    バックテストのように保有期間中の含み損益・金利を都度累積して持ち回るのではなく、
    エントリー時点の情報(entry_date/entry_price_jpy/equity_at_entry_jpy/
    entry_commission_jpy)から毎回再計算する(累積値の更新漏れによるバグを避けるため)。
    """
    if (
        snapshot.entry_price_jpy is None
        or snapshot.entry_date is None
        or snapshot.equity_at_entry_jpy is None
    ):
        raise ValueError("保有中でないsnapshotに対してcompute_equity_nowは呼べない")
    unrealized_pnl = (current_price_jpy - snapshot.entry_price_jpy) * snapshot.shares
    days_held = (_jst_date(now) - _jst_date(snapshot.entry_date)).days
    interest_accrued = (
        snapshot.entry_price_jpy
        * snapshot.shares
        * REGIME_LEVERAGE_INTEREST_ANNUAL
        / 365
        * days_held
    )
    commission = snapshot.entry_commission_jpy or 0.0
    return snapshot.equity_at_entry_jpy + unrealized_pnl - interest_accrued - commission


def _exit_equity(
    snapshot: RegimeLeverageSnapshot, exit_price_jpy: float, usdjpy_rate: float, now: datetime
) -> float:
    """決済の評価額(円)。建てる回と同じ率と上限で、決済の値段のドル×株数の手数料を
    決済に使ったドル円で円にして引く(バックテストは建てる日も降りる日も片道の費用を引く。#3940)。
    """
    exit_notional_usd = exit_price_jpy / usdjpy_rate * snapshot.shares
    exit_commission_jpy = _calc_commission_usd(exit_notional_usd) * usdjpy_rate
    return compute_equity_now(snapshot, exit_price_jpy, now) - exit_commission_jpy


def decide_weekly_entry(
    cash_jpy: float,
    week_close_usd: float,
    ma200_usd: float,
    atr14_usd: float,
    usdjpy_rate: float,
    now: datetime,
) -> RegimeLeverageDecision:
    """未保有時の週次判定: レジームが上昇なら新規エントリーする。"""
    regime_up = week_close_usd > ma200_usd
    if not regime_up:
        return _cash_preserved_noop(cash_jpy, week_close_usd, usdjpy_rate)

    entry_price_usd = week_close_usd * (1 + REGIME_LEVERAGE_SLIPPAGE_PCT)
    entry_price_jpy = entry_price_usd * usdjpy_rate
    notional_target_usd = (cash_jpy / usdjpy_rate) * REGIME_LEVERAGE_RATIO
    shares = float(int(notional_target_usd // entry_price_usd))
    if shares <= 0:
        # レジームが下の回と同じ weekly_noop を返すため、株数0の道に入ったことをログで分ける(#2220)
        logger.info(
            "レジームレバレッジ戦略(週次): 株数が0のため建てません"
            "(notional_target_usd=%.4f, entry_price_usd=%.4f)",
            notional_target_usd,
            entry_price_usd,
        )
        return _cash_preserved_noop(cash_jpy, week_close_usd, usdjpy_rate)

    commission_jpy = _calc_commission_usd(entry_price_usd * shares) * usdjpy_rate
    stop_price_jpy = (
        week_close_usd - REGIME_LEVERAGE_INITIAL_STOP_ATR_MULT * atr14_usd
    ) * usdjpy_rate

    return RegimeLeverageDecision(
        action="entry",
        reason="regime_entry",
        spy_price_usd=week_close_usd,
        usdjpy_rate=usdjpy_rate,
        shares=shares,
        entry_date=now,
        entry_price_jpy=entry_price_jpy,
        entry_commission_jpy=commission_jpy,
        equity_at_entry_jpy=cash_jpy,
        stop_price_jpy=stop_price_jpy,
        equity_now_jpy=cash_jpy - commission_jpy,
        maintenance_ratio=None,
    )


def decide_weekly_exit(
    snapshot: RegimeLeverageSnapshot,
    week_close_usd: float,
    ma200_usd: float,
    usdjpy_rate: float,
    now: datetime,
) -> RegimeLeverageDecision:
    """保有中の週次判定: レジーム転換のみ判定する(初期損切り・マージンコールは日次ジョブが担当)。"""
    current_price_jpy = week_close_usd * usdjpy_rate
    equity_now = compute_equity_now(snapshot, current_price_jpy, now)
    regime_up = week_close_usd > ma200_usd

    if regime_up:
        return _held_position_noop(
            snapshot,
            reason="weekly_noop",
            spy_price_usd=week_close_usd,
            usdjpy_rate=usdjpy_rate,
            equity_now_jpy=equity_now,
            maintenance_ratio=None,
        )

    exit_price_jpy = current_price_jpy * (1 - REGIME_LEVERAGE_SLIPPAGE_PCT)
    exit_equity = _exit_equity(snapshot, exit_price_jpy, usdjpy_rate, now)
    return _closed_position_decision(
        reason="regime_flip",
        spy_price_usd=week_close_usd,
        usdjpy_rate=usdjpy_rate,
        equity_now_jpy=exit_equity,
    )


def _initial_stop_fill_price_jpy(
    stop_price_jpy: float, day_open_usd: Optional[float], usdjpy_rate: float
) -> float:
    """初期損切りの約定の値段(スリッページの前)を返す。始値が損切りの線より下なら始値、
    始値が無い・NaN・0以下なら線の値段にして WARNING を出す(決済は止めない。#2138)。
    """
    if day_open_usd is None or pd.isna(day_open_usd) or day_open_usd <= 0:
        logger.warning(
            "レジームレバレッジ戦略(日次): 始値が無いか不正のため、損切りの線の値段で決済します"
            "(day_open_usd=%s, stop_price_jpy=%s)",
            day_open_usd,
            stop_price_jpy,
        )
        return stop_price_jpy
    return min(stop_price_jpy, day_open_usd * usdjpy_rate)


def decide_daily_check(
    snapshot: RegimeLeverageSnapshot,
    day_low_usd: float,
    usdjpy_rate: float,
    now: datetime,
    day_open_usd: Optional[float] = None,
) -> RegimeLeverageDecision:
    """保有中の日次判定: マージンコール→初期損切りの優先順位で当日安値ベースに判定する
    (バックテストのrun_levered_regimeと同じ優先順位)。初期損切りの決済の値段は、寄りが
    損切りの線を割った日は始値にする(線の値段では売れないため。#2138)。
    """
    day_low_jpy = day_low_usd * usdjpy_rate
    equity_at_low = compute_equity_now(snapshot, day_low_jpy, now)
    value_at_low = day_low_jpy * snapshot.shares
    maintenance_ratio = equity_at_low / value_at_low if value_at_low > 0 else 0.0

    if value_at_low > 0 and maintenance_ratio < REGIME_LEVERAGE_MARGIN_MAINTENANCE:
        exit_price_jpy = day_low_jpy * (1 - REGIME_LEVERAGE_SLIPPAGE_PCT)
        exit_equity = _exit_equity(snapshot, exit_price_jpy, usdjpy_rate, now)
        return _closed_position_decision(
            reason="margin_call",
            spy_price_usd=day_low_usd,
            usdjpy_rate=usdjpy_rate,
            equity_now_jpy=exit_equity,
            maintenance_ratio=maintenance_ratio,
        )

    if snapshot.stop_price_jpy is not None and day_low_jpy <= snapshot.stop_price_jpy:
        fill_price_jpy = _initial_stop_fill_price_jpy(
            snapshot.stop_price_jpy, day_open_usd, usdjpy_rate
        )
        exit_price_jpy = fill_price_jpy * (1 - REGIME_LEVERAGE_SLIPPAGE_PCT)
        exit_equity = _exit_equity(snapshot, exit_price_jpy, usdjpy_rate, now)
        return _closed_position_decision(
            reason="initial_stop",
            spy_price_usd=day_low_usd,
            usdjpy_rate=usdjpy_rate,
            equity_now_jpy=exit_equity,
            maintenance_ratio=maintenance_ratio,
        )

    return _held_position_noop(
        snapshot,
        reason="daily_noop",
        spy_price_usd=day_low_usd,
        usdjpy_rate=usdjpy_rate,
        equity_now_jpy=equity_at_low,
        maintenance_ratio=maintenance_ratio,
    )


def load_spy_daily_frame(
    market_data_port: MarketDataPort, symbol: str, extra_days: int = 0
) -> pd.DataFrame:
    """判定の日足を、今日から 400 + extra_days 暦日前まで読む(週の表も使う。#3182)。"""
    end = datetime.now()
    start = end - timedelta(days=SPY_DAILY_LOOKBACK_DAYS + extra_days)
    df = market_data_port.get_stock_data(
        symbol, "us", start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")
    )
    return build_weekly_frame(df)


def _load_usdjpy_frame(market_data_port: MarketDataPort) -> pd.DataFrame:
    """ドル円の日足を、最終行を確かめて返す(足の日のレートにも使う。#3017)。

    最終行の終値がNaNまたは0以下(データ劣化時)の場合はRuntimeErrorを送出する
    (NaN比較は常にFalseになり、マージンコール・損切りの判定が黙って飛んでNaNの
    評価額が記録されるため。スケジューラーのリトライ・Discord通知に乗せる。#871)。

    最終行の日付が、引けたはずの SPY の足の日より2平日以上古い場合もRuntimeErrorを送出する
    (取得が止まると窓の中の古いレートで建値・損切りを判定して成功で終わるため。#1621)。
    遅れは平日の数で数える。ドル円は米国の休場の平日にも動き、週末だけ止まるため。
    1平日の遅れは、足の更新の遅れやドル円だけの休場として通す。
    """
    end = datetime.now()
    start = end - timedelta(days=10)
    fx_df = market_data_port.get_forex_data(
        "JPY=X", start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")
    )
    usdjpy_rate = float(fx_df["Close"].iloc[-1])
    if pd.isna(usdjpy_rate) or usdjpy_rate <= 0:
        raise RuntimeError(
            "レジームレバレッジ戦略: ドル円の最終行の終値が不正のため判定を中止しました"
            f"(usdjpy_rate={usdjpy_rate})"
        )
    last_fx_bar = _last_bar_date(fx_df)
    expected_bar = _latest_expected_bar_date(datetime.now(_JST))
    if _weekdays_behind(last_fx_bar, expected_bar) > _USDJPY_MAX_WEEKDAYS_BEHIND:
        raise RuntimeError(
            "レジームレバレッジ戦略: ドル円の最後の足が古いため判定を中止しました"
            f"(last_fx_bar={last_fx_bar}, expected={expected_bar})"
        )
    return fx_df


def _log_weekly_material(
    week_close_usd: float, ma200_usd: float, atr14_usd: float, cash_jpy: Optional[float]
) -> None:
    """週次の判定の材料を INFO の1行で出す。cash_jpy が None なら保有中の回(#2220)。

    建てなかった週に、終値が線からどれだけ離れていたかと現金を後から読み返せるようにする。
    """
    logger.info(
        "レジームレバレッジ戦略(週次): 判定の材料(week_close_usd=%.4f, ma200_usd=%.4f,"
        " atr14_usd=%.4f, distance_from_ma200=%.4f, held=%s, cash_jpy=%s)",
        week_close_usd,
        ma200_usd,
        atr14_usd,
        week_close_usd / ma200_usd - 1,
        cash_jpy is None,
        f"{cash_jpy:.0f}" if cash_jpy is not None else None,
    )


def run_regime_leverage_weekly_check(
    market_data_port: MarketDataPort,
) -> RegimeLeverageDecision:
    """週次ジョブ本体: レジーム転換の判定、または未保有時の新規エントリー判定を行い、
    結果をDBに記録して返す。

    MA200/ATR14がNaN(取得データが200/14日分に満たない等、データ劣化時)の場合は
    判定を行わず、DBにも書かない(NaN比較は常にFalseになるため、誤って「レジーム下降」と
    解釈して保有ポジションを強制決済してしまうことを防ぐ)。保有の有無によらず
    RuntimeErrorを送出する(レジーム転換・新規エントリーの判定はこの週次の回だけが見るため、
    判定が飛んだことをスケジューラーのリトライ・補完・Discord通知に乗せる。#870・#1583)。
    MA200/ATR14は欠けた行を除いた日足から計算するため、NaNになるのは最後の行が欠けたときか
    データが足りないとき(#1228)。

    最後の足が引けたはずの米国の営業日より古い回も、同じ理由で判定せず、DBにも書かずに
    RuntimeErrorを送出する(足が届いていない回を前の足で判定して成功で終えると、補完に
    乗らない。#1608)。金曜が休場の週は木曜の足がその週の最後の足なので失敗にしない。

    最後の足の出来高が極端に少ない(途中の足とみなす)回も、判定せず、DBにも書かずに
    RuntimeErrorを送出する。終値は引けの値に直りうるので、日次の損切りと違って転換の決済に
    当たる回でも書かず、補完の回が取り直した終値で判定する(#2149)。
    """
    from config.settings import REGIME_LEVERAGE_SYMBOL

    df = load_spy_daily_frame(market_data_port, REGIME_LEVERAGE_SYMBOL)
    usdjpy_rate = float(_load_usdjpy_frame(market_data_port)["Close"].iloc[-1])
    latest_row = df.iloc[-1]
    week_close_usd = float(latest_row["Close"])
    ma200_usd = float(latest_row["MA200"])
    atr14_usd = float(latest_row["ATR14"])
    snapshot = get_latest_snapshot()
    if pd.isna(ma200_usd) or pd.isna(atr14_usd):
        shares = snapshot.shares if snapshot is not None else 0.0
        raise RuntimeError(
            "レジームレバレッジ戦略(週次): MA200またはATR14がNaNのため判定を中止しました"
            f"(ma200_usd={ma200_usd}, atr14_usd={atr14_usd}, shares={shares})"
        )
    now = datetime.now(_JST)
    last_bar = _last_bar_date(df)
    expected_bar = _latest_expected_bar_date(now)
    if last_bar < expected_bar:
        raise RuntimeError(
            "レジームレバレッジ戦略(週次): 引けたはずの足が届いていないため判定を中止しました"
            f"(last_bar={last_bar}, expected={expected_bar})"
        )
    volume_ratio = partial_bar_volume_ratio(df, df.index[-1])
    if volume_ratio is not None:
        raise RuntimeError(
            "レジームレバレッジ戦略(週次): 最後の足の出来高が少なく途中の足とみなすため判定を"
            f"中止しました(last_bar={last_bar}, volume_ratio={volume_ratio:.3f})"
        )

    if snapshot is None or snapshot.shares <= 0:
        from config.settings import REGIME_LEVERAGE_INITIAL_CAPITAL_JPY

        cash_jpy = (
            snapshot.equity_now_jpy if snapshot is not None else REGIME_LEVERAGE_INITIAL_CAPITAL_JPY
        )
        _log_weekly_material(week_close_usd, ma200_usd, atr14_usd, cash_jpy)
        decision = decide_weekly_entry(
            cash_jpy, week_close_usd, ma200_usd, atr14_usd, usdjpy_rate, now
        )
    else:
        _log_weekly_material(week_close_usd, ma200_usd, atr14_usd, None)
        # 建てた後の分割の比で直して判定し、持ち越す行は建てた日の単位で書く(#3367)
        held = split_adjusted_snapshot(market_data_port, REGIME_LEVERAGE_SYMBOL, snapshot)
        decision = decide_weekly_exit(held, week_close_usd, ma200_usd, usdjpy_rate, now)
        decision = keep_entry_units(decision, snapshot)

    insert_snapshot(decision)
    return decision


def run_regime_leverage_daily_margin_check(
    market_data_port: MarketDataPort,
) -> Optional[RegimeLeverageDecision]:
    """日次ジョブ本体: 保有中の場合のみ、初期損切り・マージンコールを判定する。

    未保有の場合はNoneを返す(何もしない)。保有中に当日安値(Low)がNaN(データ劣化時)の
    足があり、その手前の足で決済に当たらない場合はRuntimeErrorを送出する(損切り・
    マージンコールの判定が飛んだことをスケジューラーのリトライ・Discord通知に乗せるため。
    #860・#1228)。引けたはずの足が届いていない回の noop は行を書かない(#1608)。その足が
    2営業日以上古い回は、判定の止まりに気づけるようRuntimeErrorを送出する(#1620)。前の回の後の
    営業日の足が、後の足より手前で丸ごと欠けた回も、欠けた日の安値を判定しないまま進まないよう
    行を書かずRuntimeErrorを送出する(#1633)。最後の足の出来高が極端に少ない(途中の足とみなす)
    回の noop も、行を書かずWARNINGを出す(#2144)。手元の足で決済に当たる回は、足が古くても、途中の
    足が欠けていても決済を書く。
    """
    from config.settings import REGIME_LEVERAGE_SYMBOL

    snapshot = get_latest_snapshot()
    if snapshot is None or snapshot.shares <= 0:
        return None

    df = load_spy_daily_frame(market_data_port, REGIME_LEVERAGE_SYMBOL)
    fx_df = _load_usdjpy_frame(market_data_port)
    usdjpy_rate = float(fx_df["Close"].iloc[-1])
    now = datetime.now(_JST)
    # 前の回で判定した時刻は、日次の回の行(daily_noop)か建てた行で覚える。週次の回は損切りを
    # 判定しないため、週次の行の時刻を使うとその前に引けた足(金曜の足など)を飛ばす。最新の行が
    # 週次の行なら、その前の日次の行を読み、その後に落ちた回の足も判定する(#933)
    if snapshot.reason == "daily_noop":
        last_checked_at: Optional[datetime] = snapshot.executed_at
    else:
        last_checked_at = get_last_daily_check_at()
    bars = select_unchecked_closed_bars(df, last_checked_at, now)
    if bars.empty:
        raise RuntimeError(
            "レジームレバレッジ戦略(日次): 保有中に引けた日足が無いため判定を中止しました"
            f"(shares={snapshot.shares})"
        )

    # 前の回の後に引けた足を古い順に判定し、最初に決済となった足で決済する(#891)。
    # 安値の欠けた足に当たったら、その手前までで決済に当たらなければ投げる(#1228)
    last_bar = _last_bar_date(bars)
    missing = _missing_business_days(df, last_checked_at, last_bar) if last_checked_at else []
    # 建てた後の分割の比で直して判定し、持ち越す行は建てた日の単位で書く(#3367)
    held = split_adjusted_snapshot(market_data_port, REGIME_LEVERAGE_SYMBOL, snapshot)
    day_lows_usd = [float(low) for low in bars["Low"]]
    # 始値は決済の値段だけに使う。欠けても判定は止めない(#2138)
    day_opens_usd: list[Optional[float]] = [None] * len(day_lows_usd)
    if "Open" in bars.columns:
        day_opens_usd = [float(open_usd) for open_usd in bars["Open"]]
    for i, (low, open_usd) in enumerate(zip(day_lows_usd, day_opens_usd)):
        if pd.isna(low):
            raise RuntimeError(
                "レジームレバレッジ戦略(日次): 保有中に当日安値(Low)がNaNのため判定を中止しました"
                f"(shares={snapshot.shares})"
            )
        if i == len(day_lows_usd) - 1:
            decision = decide_daily_check(held, low, usdjpy_rate, now, open_usd)
            decision = keep_entry_units(decision, snapshot)
        else:
            # 最後でない足は、その足の日のドル円と引けの時刻で判定し、決済の行もその時刻で
            # 書く(判定した回の今のレートと日数で書かない。#3017)
            bar_close = _bar_close_at(bars.index[i])
            bar_rate = usdjpy_at_bar(fx_df, bars.index[i], usdjpy_rate)
            decision = decide_daily_check(held, low, bar_rate, bar_close, open_usd)
            if decision.action == "exit":
                decision = replace(decision, executed_at=bar_close)
        if decision.action == "exit":
            if missing:
                logger.warning(
                    "レジームレバレッジ戦略(日次): 途中の足が欠けたまま決済を書きます(missing=%s)",
                    missing,
                )
            insert_snapshot(decision)
            return decision
    # 行を書くと判定の時刻が欠けた日の後へ進み、後で足が届いても判定しない。止まり続けないよう
    # 手元の足の決済は上で書き、決済に当たらない回は投げて知らせに乗せる(#1633)
    if missing:
        raise RuntimeError(
            "レジームレバレッジ戦略(日次): 途中の営業日の足が欠けているため判定を中止しました"
            f"(missing={[day.isoformat() for day in missing]}, last_bar={last_bar},"
            f" shares={snapshot.shares})"
        )
    # noop の行の時刻は次の回の「前の回」になる。引けたはずの足が届いていない回に行を書くと、
    # 遅れて届いた足の引けがその時刻より前になり、次の回が判定しない(#1608)
    expected_bar = _latest_expected_bar_date(now)
    if last_bar < expected_bar:
        # 1回の遅れは次の回が判定するが、足が止まると古い足の noop が続き、損切りとマージン
        # コールの判定が黙って止まる。遅れが続いたら投げて知らせに乗せる(#1620)
        behind = _us_business_days_behind(last_bar, expected_bar)
        if behind >= _DAILY_STALE_BUSINESS_DAYS:
            raise RuntimeError(
                f"レジームレバレッジ戦略(日次): 足が{behind}営業日古いため判定を中止しました"
                f"(last_bar={last_bar}, expected={expected_bar}, shares={snapshot.shares})"
            )
        logger.warning(
            "レジームレバレッジ戦略(日次): 足が届いていないため判定の時刻を進めません"
            "(last_bar=%s, expected=%s)",
            last_bar,
            expected_bar,
        )
        return decision
    # 途中の足の安値で行を書くと、後で安値が直っても判定しない。行を書かなければ、次の回が
    # 取り直した値で判定する(後ろに新しい足が届けば、その足で判定の時刻が進む。#2144)
    volume_ratio = partial_bar_volume_ratio(df, bars.index[-1])
    if volume_ratio is not None:
        logger.warning(
            "レジームレバレッジ戦略(日次): 最後の足の出来高が少なく途中の足とみなすため、判定の"
            "時刻を進めません(last_bar=%s, volume_ratio=%.3f)",
            last_bar,
            volume_ratio,
        )
        return decision
    insert_snapshot(decision)
    return decision
