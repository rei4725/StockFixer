"""紙のレジームレバレッジ戦略の記録 regime_leverage_log を読み返し、日ごとの流れの表を作る（#2094）。

書く側（trading/regime_leverage_strategy/service.py）は、週次と日次の判定のたびに1行を足す。
ここでは読むだけで、日本時間の日付ごとに最後の行（id が一番大きい行）の状態を1行にした表を作る。
本番のジョブには組み込まない。

- executed_at は UTC の時刻として読み、日本時間の日付で日を分ける
- 同じ日に複数の行があれば、action・reason・数値は最後の行から取り、その日の理由を reasons に
  並べる（例: "daily_noop; regime_entry"）
- change_from_entry は equity_now_jpy / equity_at_entry_jpy - 1。建玉が無く equity_at_entry_jpy が
  無い（または 0 の）日は空にする
- 末尾の spy_price_usd・usdjpy_rate はその日の最後の行の値、stop_cushion は
  spy_price_usd * usdjpy_rate / stop_price_jpy - 1（損切りの線より何割上にいるか）。
  stop_price_jpy が無い・0 以下、または値が無い日は空にする（#3139）
- 日次の回の行（daily_noop）の spy_price_usd はその日の安値なので、その日の stop_cushion は安値で測った値
- 分割の比を読む split_factor を渡すと、建てた後の分割の行の shares・stop_price_jpy を今の単位に
  直してから stop_cushion を出し、比が取れない行の stop_cushion は空にする（#3378）
- 右端の3列（#3892）は、その日の最後の行の値で測る。position_value_jpy は株数（分割の比で行の値段の
  単位に直した数。損切りの線の無い行でも直す）× spy_price_usd × usdjpy_rate、leverage は
  position_value_jpy / equity_now_jpy（評価額が 0 以下なら空）、net_cash_jpy は
  equity_now_jpy - position_value_jpy（負は借りている額）。持ち高のある行で比が取れない・
  SPY の値かドル円の無い行は3列とも空、持ち高 0 の行は値段が無くても 0・0・評価額。
  日次の回の行の値はその日の安値で測った値で、leverage は建てた後の値動きで設定の倍率からずれる

build_regime_leverage_round_trips は、建てた行と次の決済の行を組にした1往復ごとの表を作る（#2222）。
往復の組み方は iter_regime_round_trips の1か所に置き、含み損の表（regime_leverage_trip_excursions）も
それを使う（#3664）。
build_regime_leverage_summary は、期間を通した騰落・落ち込み・年率・Calmar・往復の数を1行にする（#3095）。
build_regime_weekly_returns は、日次の評価額の系列から紙の週ごとの騰落の表を作る（#3177）。
持ち高の系列を渡すと、週の境の土日に週次の回の行が無く持ち高のある週を空にする（#3797）。
build_regime_weeks_table は、SPY の日足から週の最後の足ごとの終値・200日線・離れの表を作る（#3159）。

BC の独立の契約により trading の型は import せず、同じ名前の属性を持つ行を受け取る。
"""

import logging
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Iterator, Optional, Protocol

import pandas as pd

from src.reporting.markdown_table import format_markdown_table
from src.utils.japan_time import JAPAN_TIMEZONE
from src.utils.logger import get_logger

JST = JAPAN_TIMEZONE
REASON_SEPARATOR = "; "
_COLUMNS = [
    "date",
    "rows",
    "action",
    "reason",
    "reasons",
    "shares",
    "equity_now_jpy",
    "equity_at_entry_jpy",
    "change_from_entry",
    "maintenance_ratio",
    "stop_price_jpy",
    "spy_price_usd",
    "usdjpy_rate",
    "stop_cushion",
    "position_value_jpy",
    "leverage",
    "net_cash_jpy",
]
_TRADE_COLUMNS = [
    "entry_date",
    "exit_date",
    "exit_reason",
    "equity_at_entry_jpy",
    "equity_after_exit_jpy",
    "return_rate",
    "holding_days",
]
_SUMMARY_COLUMNS = [
    "first_date",
    "last_date",
    "days",
    "equity_first_jpy",
    "equity_last_jpy",
    "total_return",
    "max_drawdown",
    "annualized_return",
    "calmar",
    "round_trips",
    "closed_trips",
    "wins",
    "peak_date",
    "current_drawdown",
    # 同じ期間の指数の買い持ちの値（#3695）。--benchmark を渡さないときは空
    "benchmark_symbol",
    "benchmark_total_return",
    "benchmark_max_drawdown",
    "benchmark_annualized_return",
]
_WEEK_COLUMNS = [
    "week_end",
    "close_usd",
    "ma200_usd",
    "distance_from_ma200",
    "atr14_usd",
    "regime_up",
]

logger = get_logger(__name__)

# since を受け取り、since の日より後の分割の比の積を返す（取れなければ None）
SplitFactorReader = Callable[[Any], Optional[float]]


class RegimeLeverageLogRow(Protocol):
    """regime_leverage_log の1行のうち、表に使う属性（読むだけ）。"""

    @property
    def id(self) -> int: ...

    @property
    def executed_at(self) -> datetime: ...

    @property
    def action(self) -> str: ...

    @property
    def reason(self) -> str: ...

    @property
    def shares(self) -> float: ...

    @property
    def equity_now_jpy(self) -> float: ...

    @property
    def equity_at_entry_jpy(self) -> Optional[float]: ...

    @property
    def stop_price_jpy(self) -> Optional[float]: ...

    @property
    def maintenance_ratio(self) -> Optional[float]: ...

    @property
    def spy_price_usd(self) -> Optional[float]: ...

    @property
    def usdjpy_rate(self) -> Optional[float]: ...


def to_jst_date(executed_at: datetime) -> date:
    """UTC の時刻（naive は UTC とみなす）を日本時間の日付にする。"""
    if executed_at.tzinfo is None:
        executed_at = executed_at.replace(tzinfo=timezone.utc)
    return executed_at.astimezone(JST).date()


def _change_from_entry(equity_now: float, equity_at_entry: Optional[float]) -> Optional[float]:
    if equity_at_entry is None or equity_at_entry == 0:
        return None
    return equity_now / equity_at_entry - 1.0


def _stop_cushion(
    spy_price_usd: Optional[float],
    usdjpy_rate: Optional[float],
    stop_price_jpy: Optional[float],
) -> Optional[float]:
    if spy_price_usd is None or usdjpy_rate is None:
        return None
    if stop_price_jpy is None or stop_price_jpy <= 0:
        return None
    return spy_price_usd * usdjpy_rate / stop_price_jpy - 1.0


def _to_utc_date(executed_at: datetime) -> date:
    """UTC の時刻（naive は UTC とみなす）の UTC の日付。行の足の米国の日付に当たる。"""
    if executed_at.tzinfo is not None:
        executed_at = executed_at.astimezone(timezone.utc)
    return executed_at.date()


def _split_ratio(
    row: RegimeLeverageLogRow, split_factor: Optional[SplitFactorReader]
) -> Optional[float]:
    """建てた日の単位を、その行の値段の単位に直す比（#3378）。直せなければ None。

    比は「建てた日より後の分割の比の積 ÷ 行の足の日より後の分割の比の積」。split_factor が
    None・建玉の無い行は 1.0。
    """
    entry_date = getattr(row, "entry_date", None)
    if split_factor is None or entry_date is None:
        return 1.0
    after_entry = split_factor(entry_date)
    after_row = split_factor(_to_utc_date(row.executed_at))
    if after_entry is None or after_row is None or after_row <= 0:
        return None
    return after_entry / after_row


def _position_columns(
    row: RegimeLeverageLogRow,
    split_factor: Optional[SplitFactorReader],
    spy_price_usd: Optional[float],
    usdjpy_rate: Optional[float],
) -> tuple[Optional[float], Optional[float], Optional[float]]:
    """持ち高の時価・評価額に対する倍率・差し引きの現金（#3892）。測れなければ3つとも None。"""
    equity = row.equity_now_jpy
    if row.shares == 0:
        return 0.0, (0.0 if equity > 0 else None), equity
    ratio = _split_ratio(row, split_factor)
    if ratio is None or spy_price_usd is None or usdjpy_rate is None:
        return None, None, None
    value = row.shares * ratio * spy_price_usd * usdjpy_rate
    return value, (value / equity if equity > 0 else None), equity - value


def build_regime_leverage_trend(
    rows: Iterable[RegimeLeverageLogRow],
    split_factor: Optional[SplitFactorReader] = None,
) -> pd.DataFrame:
    """日本時間の日付ごとに、最後の行の状態と、その日の行の数・理由の並びを1行にした表を返す。

    split_factor を渡すと、建てた日の単位で書かれた shares・stop_price_jpy を、その行の値段の
    単位に直してから stop_cushion を出す（#3378）。split_factor は since を受け取り、since の日より
    後の分割の比の積を返す（分割の記録が取れない・記録待ちの段差があれば None）。行の足の日は
    executed_at の UTC の日付とみなす。比が取れない行は stop_cushion を空にし、shares・
    stop_price_jpy は建てた日の単位のまま出す。None なら直さない。
    """
    by_day: dict[date, list[RegimeLeverageLogRow]] = {}
    for row in rows:
        by_day.setdefault(to_jst_date(row.executed_at), []).append(row)
    records = []
    for day in sorted(by_day):
        day_rows = sorted(by_day[day], key=lambda r: r.id)
        last = day_rows[-1]
        # 評価額の線だけを使う呼び手の行は SPY の値とドル円を持たないことがあり、そのときは空にする
        spy_price: Optional[float] = getattr(last, "spy_price_usd", None)
        usdjpy: Optional[float] = getattr(last, "usdjpy_rate", None)
        shares = last.shares
        stop_price = last.stop_price_jpy
        ratio = _split_ratio(last, split_factor) if stop_price is not None else 1.0
        if ratio is not None and ratio != 1.0:
            shares = shares * ratio
            stop_price = stop_price / ratio if stop_price is not None else None
        cushion = _stop_cushion(spy_price, usdjpy, stop_price) if ratio is not None else None
        position, leverage, net_cash = _position_columns(last, split_factor, spy_price, usdjpy)
        records.append(
            {
                "date": day.isoformat(),
                "rows": len(day_rows),
                "action": last.action,
                "reason": last.reason,
                "reasons": REASON_SEPARATOR.join(r.reason for r in day_rows),
                "shares": shares,
                "equity_now_jpy": last.equity_now_jpy,
                "equity_at_entry_jpy": last.equity_at_entry_jpy,
                "change_from_entry": _change_from_entry(
                    last.equity_now_jpy, last.equity_at_entry_jpy
                ),
                "maintenance_ratio": last.maintenance_ratio,
                "stop_price_jpy": stop_price,
                "spy_price_usd": spy_price,
                "usdjpy_rate": usdjpy,
                "stop_cushion": cushion,
                "position_value_jpy": position,
                "leverage": leverage,
                "net_cash_jpy": net_cash,
            }
        )
    df = pd.DataFrame(records, columns=_COLUMNS)
    if not df.empty:
        df["rows"] = df["rows"].astype(int)
    return df


def build_regime_leverage_equity_series(rows: Iterable[RegimeLeverageLogRow]) -> pd.Series:
    """日本時間の日付ごとに最後の行の equity_now_jpy を並べた日次の系列を返す（#3077）。

    月次の損益曲線の図と CSV の線に使う。index は日付（DatetimeIndex）、行が無ければ空の系列。
    日次の回の行（daily_noop）の評価額はその日の安値で測った値なので、保有中の日の線は
    終値で測るより低めに出る。
    """
    trend = build_regime_leverage_trend(rows)
    if trend.empty:
        return pd.Series(dtype=float)
    return pd.Series(
        trend["equity_now_jpy"].astype(float).to_numpy(),
        index=pd.DatetimeIndex(pd.to_datetime(trend["date"])),
    )


def build_regime_leverage_shares_series(rows: Iterable[RegimeLeverageLogRow]) -> pd.Series:
    """日本時間の日付ごとに最後の行の shares を並べた日次の系列を返す（#3797）。

    build_regime_weekly_returns に渡し、週の境の土日に行の無い週で持ち高があったかを読む。
    index は build_regime_leverage_equity_series と同じ日付、行が無ければ空の系列。
    """
    trend = build_regime_leverage_trend(rows)
    if trend.empty:
        return pd.Series(dtype=float)
    return pd.Series(
        trend["shares"].astype(float).to_numpy(),
        index=pd.DatetimeIndex(pd.to_datetime(trend["date"])),
    )


def _last_value_on_or_before(equity: pd.Series, day: date) -> Optional[float]:
    upto = equity[equity.index <= pd.Timestamp(day)]
    return float(upto.iloc[-1]) if not upto.empty else None


def _missing_weekend_row(equity: pd.Series, shares: Optional[pd.Series], sunday: date) -> bool:
    """sunday の前の土曜と sunday に行が無く、その前の行で持ち高があれば True（#3797）。

    週次の回（土曜、補完は日曜まで）の行が無いと、前の値は金曜の日次の回の行（木曜の足の安値）に
    なる。持ち高が 0 なら評価額は現金のままで前の値で測っても変わらないので欠けにしない。
    shares が None なら確かめない。
    """
    if shares is None:
        return False
    saturday = sunday - timedelta(days=1)
    weekend = (equity.index >= pd.Timestamp(saturday)) & (equity.index <= pd.Timestamp(sunday))
    if weekend.any():
        return False
    held = _last_value_on_or_before(shares, sunday)
    return held is not None and held != 0


def _to_date(text: Any) -> Optional[date]:
    try:
        return date.fromisoformat(str(text))
    except ValueError:
        return None


def build_regime_weekly_returns(
    equity: pd.Series,
    weeks: Iterable[tuple[str, Any, Any]],
    shares: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """週ごとの紙のレジームレバレッジの騰落を、week と regime_weekly_return の表で返す（#3177）。

    equity は build_regime_leverage_equity_series の日次の系列、weeks は (week, start, end) の並び
    （start・end は米国の月〜金の日付の ISO 文字列）。騰落は
    「日本時間の日付が end + 2日（次の日曜）以前の最後の評価額 ÷ start - 1日（前の日曜）以前の
    最後の評価額 - 1」。どちらかの評価額が無い週、分母が 0 以下の週、日付が読めない週は空にする。
    日次の回の行（daily_noop）の評価額はその日の安値で測った値なので、週の騰落は終値で測るより
    低めに出ることがある。

    shares は build_regime_leverage_shares_series の日次の系列（#3797）。渡すと、前の日曜か次の
    日曜の側で、土日に週次の回の行が無く、その前の行で持ち高のある週は、金曜の日次の回の行
    （木曜の足の安値）で測ることになるので空にし、WARNING を出す。None なら確かめない。
    """
    records = []
    for week, start, end in weeks:
        value: Optional[float] = None
        start_day, end_day = _to_date(start), _to_date(end)
        if start_day is not None and end_day is not None and not equity.empty:
            prev_sunday = start_day - timedelta(days=1)
            next_sunday = end_day + timedelta(days=2)
            before = _last_value_on_or_before(equity, prev_sunday)
            after = _last_value_on_or_before(equity, next_sunday)
            if before is not None and after is not None and before > 0:
                value = after / before - 1.0
            missing = [
                d.isoformat()
                for d in (prev_sunday, next_sunday)
                if _missing_weekend_row(equity, shares, d)
            ]
            if value is not None and missing:
                logger.warning(
                    "紙の regime: 金曜の引けを判定した行が無いため週 %s の騰落を空にする: %s",
                    week,
                    missing,
                )
                value = None
        records.append({"week": week, "regime_weekly_return": value})
    df = pd.DataFrame(records, columns=["week", "regime_weekly_return"])
    df["regime_weekly_return"] = df["regime_weekly_return"].astype(float)
    return df


def entry_equity_jpy(entry: RegimeLeverageLogRow) -> float:
    """建てたときの評価額。建てた行の equity_at_entry_jpy、無ければ equity_now_jpy（#3664）。"""
    return (
        entry.equity_at_entry_jpy if entry.equity_at_entry_jpy is not None else entry.equity_now_jpy
    )


RoundTrip = tuple[RegimeLeverageLogRow, list[RegimeLeverageLogRow], Optional[RegimeLeverageLogRow]]


def iter_regime_round_trips(
    rows: Iterable[RegimeLeverageLogRow], log: logging.Logger
) -> Iterator[RoundTrip]:
    """行を id の順に並べ、(建てた行, 往復の行の並び, 決済の行か None) を1往復ずつ返す（#3664）。

    - reason == "regime_entry" の行から次の action == "exit" の行までを1往復にする。往復の行の
      並びは、建てた行・その間の行・決済の行（決済した往復のみ）を含む
    - 決済の行の無いまま次の regime_entry が来たら、前の建玉を決済の行 None で返し、log に WARNING
    - 建てる行の無い決済の行は飛ばし、log に WARNING。建玉の無い間の行も飛ばす
    - 最後に開いたままの建玉は決済の行 None で返す
    - 警告は呼び手のモジュールの logger（log）で出す
    """
    open_entry: Optional[RegimeLeverageLogRow] = None
    trip_rows: list[RegimeLeverageLogRow] = []
    for row in sorted(rows, key=lambda r: r.id):
        if row.reason == "regime_entry":
            if open_entry is not None:
                log.warning(
                    "決済の行の無いまま次の regime_entry が来た: id=%s の建玉を未決済として扱う",
                    open_entry.id,
                )
                yield open_entry, trip_rows, None
            open_entry = row
            trip_rows = [row]
        elif open_entry is None:
            if row.action == "exit":
                log.warning("建てる行の無い決済の行を飛ばす: id=%s reason=%s", row.id, row.reason)
        elif row.action == "exit":
            trip_rows.append(row)
            yield open_entry, trip_rows, row
            open_entry = None
            trip_rows = []
        else:
            trip_rows.append(row)
    if open_entry is not None:
        yield open_entry, trip_rows, None


def _open_trade_record(entry: RegimeLeverageLogRow) -> dict[str, Any]:
    return {
        "entry_date": to_jst_date(entry.executed_at).isoformat(),
        "exit_date": None,
        "exit_reason": None,
        "equity_at_entry_jpy": entry_equity_jpy(entry),
        "equity_after_exit_jpy": None,
        "return_rate": None,
        "holding_days": None,
    }


def build_regime_leverage_round_trips(rows: Iterable[RegimeLeverageLogRow]) -> pd.DataFrame:
    """regime_entry の行とその次の決済の行（action == "exit"）を組にし、1往復を1行にした表を返す（#2222）。

    - 行は id の順に並べ直してから組にする
    - 建てたときの評価額は建てた行の equity_at_entry_jpy（無ければ equity_now_jpy）、決済の後の
      評価額は決済の行の equity_now_jpy。return_rate は 決済の後 / 建てたとき - 1
    - holding_days は日本時間の日付で数えた、建てた日から決済の日までの日数
    - 決済の前で終わる建玉は、決済の欄（exit_date・exit_reason・equity_after_exit_jpy・
      return_rate・holding_days）を空にした1行にする
    - 建てる行の無い決済の行は飛ばし、WARNING を出す
    """
    records: list[dict[str, Any]] = []
    for entry, _, exit_row in iter_regime_round_trips(rows, logger):
        record = _open_trade_record(entry)
        if exit_row is not None:
            entry_day = to_jst_date(entry.executed_at)
            exit_day = to_jst_date(exit_row.executed_at)
            record.update(
                {
                    "exit_date": exit_day.isoformat(),
                    "exit_reason": exit_row.reason,
                    "equity_after_exit_jpy": exit_row.equity_now_jpy,
                    "return_rate": _change_from_entry(
                        exit_row.equity_now_jpy, record["equity_at_entry_jpy"]
                    ),
                    "holding_days": (exit_day - entry_day).days,
                }
            )
        records.append(record)
    df = pd.DataFrame(records, columns=_TRADE_COLUMNS)
    # 未決済の行があっても日数を整数のまま出す（float にすると CSV が "7.0" になる）
    df["holding_days"] = pd.Series(
        [r["holding_days"] for r in records], index=df.index, dtype=object
    )
    return df


def build_regime_leverage_summary(
    equity: pd.Series,
    round_trips: pd.DataFrame,
    max_drawdown: Optional[float],
    annualized_return: Optional[float],
    calmar: Optional[float],
    *,
    benchmark_symbol: Optional[str] = None,
    benchmark_total_return: Optional[float] = None,
    benchmark_max_drawdown: Optional[float] = None,
    benchmark_annualized_return: Optional[float] = None,
) -> pd.DataFrame:
    """期間を通した成績を1行にした表を返す（#3095）。系列が空なら列だけの空の表。

    benchmark_* は同じ期間の指数の買い持ちの騰落・最大の落ち込み・年率で、呼ぶ側が計算した値を
    そのまま表の末尾の4列に置く（#3695）。渡さなければ空。

    equity は build_regime_leverage_equity_series の日次の系列、round_trips は
    build_regime_leverage_round_trips の表。落ち込み・年率・Calmar は呼ぶ側が計算した値を受け取る。
    日次の回の行の評価額は安値で測った値なので、max_drawdown は終値で測るより深めに出る。
    wins は決済した往復のうち return_rate > 0 の数。
    peak_date は最高値を付けた日のうち最後の日、current_drawdown は 1 - 最後の評価額 / 最高値
    （#3117）。最高値が 0 以下なら current_drawdown は空にする。
    """
    if equity.empty:
        return pd.DataFrame(columns=_SUMMARY_COLUMNS)
    first = float(equity.iloc[0])
    last = float(equity.iloc[-1])
    peak = float(equity.max())
    peak_date = equity.index[equity.to_numpy() == peak][-1]
    closed = round_trips["return_rate"].dropna()
    record = {
        "first_date": equity.index[0].date().isoformat(),
        "last_date": equity.index[-1].date().isoformat(),
        "days": len(equity),
        "equity_first_jpy": first,
        "equity_last_jpy": last,
        "total_return": _change_from_entry(last, first),
        "max_drawdown": max_drawdown,
        "annualized_return": annualized_return,
        "calmar": calmar,
        "round_trips": len(round_trips),
        "closed_trips": len(closed),
        "wins": int((closed > 0).sum()),
        "peak_date": peak_date.date().isoformat(),
        "current_drawdown": 1.0 - last / peak if peak > 0 else None,
        "benchmark_symbol": benchmark_symbol,
        "benchmark_total_return": benchmark_total_return,
        "benchmark_max_drawdown": benchmark_max_drawdown,
        "benchmark_annualized_return": benchmark_annualized_return,
    }
    return pd.DataFrame([record], columns=_SUMMARY_COLUMNS, dtype=object)


def build_regime_weeks_table(daily: pd.DataFrame, weeks: int) -> pd.DataFrame:
    """日足の表から、直近 weeks 週の週の最後の足ごとに1行にした表を返す（#3159）。

    daily は DatetimeIndex と Close・MA200・ATR14 の列を持つ日足の表（判定と同じく
    trading/regime_leverage_strategy/indicators.py の build_weekly_frame の出力）。
    週は金曜で区切る（W-FRI）。終値の欠けた足は使わない。
    distance_from_ma200 は close_usd / ma200_usd - 1、regime_up は close_usd > ma200_usd
    （判定と同じ比べ）。MA200 が NaN の週は両方を空にする。
    """
    bars = daily.dropna(subset=["Close"])
    index = pd.DatetimeIndex(bars.index)
    if index.tz is not None:
        index = index.tz_localize(None)
    bars = bars.set_axis(index)
    last_bars = bars.groupby(index.to_period("W-FRI")).tail(1)
    records = []
    for day, row in last_bars.tail(max(weeks, 0)).iterrows():
        close = float(row["Close"])
        ma200 = float(row["MA200"])
        has_ma = not pd.isna(ma200)
        records.append(
            {
                "week_end": pd.Timestamp(day).date().isoformat(),
                "close_usd": close,
                "ma200_usd": ma200,
                "distance_from_ma200": close / ma200 - 1.0 if has_ma else None,
                "atr14_usd": float(row["ATR14"]),
                "regime_up": bool(close > ma200) if has_ma else None,
            }
        )
    return pd.DataFrame(records, columns=_WEEK_COLUMNS, dtype=object)


def format_regime_leverage_trend_markdown(df: pd.DataFrame) -> str:
    """表を Markdown の表の文字列にする（行が無ければ「データなし」）。"""
    return format_markdown_table(df)
