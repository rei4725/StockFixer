"""週の成績の us に、核の regime の紙の評価額を載せる（#3648）。

核（trading/regime_leverage_strategy）は paper_orders に約定を書かず、regime_leverage_log に
評価額と株数を書く。週の成績の us は paper_orders から作るため、us の投資比率は 0、落ち込みと
年率は null のままだった。ここでは regime_leverage_log の行から、米国の日付ごとの評価額（円）と
持ち高の時価（株数 × SPY の値 × ドル円）を作り、us に約定の無い週の us の行に使う。

- 行の日は executed_at の UTC の日付（米国の足の日）。同じ日に複数の行があれば id の大きい行
- 日次の回の行（daily_noop）の値はその日の安値で測った値なので、落ち込みは終値より深めに出る
- 金曜の行が無い週は、その後の土日に落ちた週次の回の行を金曜の値に使う。それも無く持ち高の
  ある週は、木曜以前の行で測らず週の騰落を null にして WARNING を出す（#3790）
- 週の騰落は前週の最終営業日の評価額から週の金曜の評価額まで。投資比率は週の各営業日の
  前日の引けの持ち高の時価 ÷ 評価額（paper_equity の _daily_exposure と同じ数え方）
- 核の記録の始まりより前の週は載せない（None を返し、us は今までの行のまま）
- 評価額は円なので、比べる指数（ドル建て）も同じ行のドル円で円に直す（#3710）。前週の終わりか
  週の終わりの評価額の行にドル円が無い週は、今のドルの比べ方のまま残す（印は BENCHMARK_CURRENCY_KEY）
- 直す前にドルの指数と比べて書いた核の週（印の欄の無い週）は、見直しの週の外でも円の比べに
  書き直す（#3730）
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Optional

import pandas as pd

from src.trading.paper_weekly_backfill import (
    CORE_SOURCE,
    CORE_SOURCE_KEY,
    DRAWDOWN_KEY,
    DRAWDOWN_PREFIXES,
    write_week_file,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

__all__ = [
    "CORE_SOURCE",
    "CORE_SOURCE_KEY",
    "BENCHMARK_CURRENCY_KEY",
    "RegimeCoreSeries",
    "RegimeCoreWeek",
    "benchmark_in_core_currency",
    "build_regime_core_series",
    "drop_unread_core_mark",
    "fill_us_core_weeks",
    "load_regime_core",
    "regime_core_week",
    "rewrite_us_core_weeks_in_jpy",
]
_WEEK_FILE = re.compile(r"^\d{4}-W\d{2}\.json$")
# us の行に、比べる指数の騰落と落ち込みをどの通貨で測ったかを書く欄（#3710）
BENCHMARK_CURRENCY_KEY = "benchmark_currency"
USD = "USD"
JPY = "JPY"
_DAILY_REASON = "daily_noop"


@dataclass(frozen=True)
class RegimeCoreSeries:
    """核の紙の評価額と持ち高の時価（円）の日次の系列。index は米国の日付。"""

    equity: pd.Series
    gross: pd.Series
    trade_days: tuple[pd.Timestamp, ...]
    # 各日の行のドル円（行に無ければ NaN）。None なら円に直さない（#3710）
    fx: Optional[pd.Series] = None
    # True なら週の終わりと前週の終わりの金曜に行の無い週の騰落を null にする（#3790）
    needs_week_end_row: bool = False


@dataclass(frozen=True)
class RegimeCoreWeek:
    """1週の us の行に使う核の値。"""

    weekly_return: Optional[float]
    exposure: Optional[float]
    max_exposure: Optional[float]
    fills: int
    curve: pd.Series
    # 評価額と同じ行で並べたドル円と、前週の終わりから週の終わりまでのドル円の騰落（#3710）
    fx: Optional[pd.Series] = None
    fx_return: Optional[float] = None


def _utc_day(executed_at: datetime) -> pd.Timestamp:
    if executed_at.tzinfo is not None:
        executed_at = executed_at.astimezone(timezone.utc)
    return pd.Timestamp(executed_at.date())


def _gross(row: Any) -> float:
    shares = float(row.shares or 0)
    if shares == 0:
        return 0.0
    spy = getattr(row, "spy_price_usd", None)
    fx = getattr(row, "usdjpy_rate", None)
    if spy is None or fx is None:
        return float("nan")
    return abs(shares) * float(spy) * float(fx)


def _late_week_end(day: pd.Timestamp, row: Any) -> Optional[pd.Timestamp]:
    """UTC の土日に落ちた週次の回の行なら、その行が判定した金曜を返す（#3790）。

    週次の回（土 06:30 JST）を土曜 09:00 JST より後に補うと、行の日は UTC の土曜か日曜になる。
    日次の回の行（daily_noop）は週次の行ではないので None。
    """
    if day.weekday() < 5 or getattr(row, "reason", None) == _DAILY_REASON:
        return None
    return day - pd.Timedelta(days=day.weekday() - 4)


def build_regime_core_series(rows: Iterable[Any]) -> Optional[RegimeCoreSeries]:
    """regime_leverage_log の行から日次の系列を作る。行が無ければ None。

    金曜に行が無く、その後の土日に週次の回の行があれば、その行を金曜の値にも使う（#3790）。
    記録の始まりより前の金曜には寄せない（記録の始まりより前の週は今までどおり載せない）。
    """
    by_day: dict[pd.Timestamp, Any] = {}
    late: dict[pd.Timestamp, Any] = {}
    trades: list[pd.Timestamp] = []
    for row in sorted(rows, key=lambda r: r.id):
        day = _utc_day(row.executed_at)
        by_day[day] = row
        friday = _late_week_end(day, row)
        if friday is not None:
            late[friday] = row
        if row.action in ("entry", "exit"):
            trades.append(day)
    if not by_day:
        return None
    first = min(by_day)
    for friday, row in late.items():
        if friday >= first and friday not in by_day:
            by_day[friday] = row
    days = sorted(by_day)
    index = pd.DatetimeIndex(days)
    equity = pd.Series([float(by_day[d].equity_now_jpy) for d in days], index=index)
    gross = pd.Series([_gross(by_day[d]) for d in days], index=index)
    fx = pd.Series([_fx(by_day[d]) for d in days], index=index)
    return RegimeCoreSeries(
        equity=equity, gross=gross, trade_days=tuple(trades), fx=fx, needs_week_end_row=True
    )


def _fx(row: Any) -> float:
    rate = getattr(row, "usdjpy_rate", None)
    return float("nan") if rate is None or float(rate) <= 0 else float(rate)


def _on_days(series: pd.Series, days: pd.DatetimeIndex) -> pd.Series:
    """各日の、その日以前の最後の値を返す。"""
    return series.reindex(series.index.union(days)).ffill().reindex(days)


def _missing_week_end_rows(
    core: RegimeCoreSeries, gross: pd.Series, base_day: pd.Timestamp, week_end: pd.Timestamp
) -> list[str]:
    """前週の終わりと週の終わりのうち、行が無く、前の行で持ち高のある日を返す（#3790）。

    前の行で持ち高が 0 なら、評価額は現金のままで前の値で埋めても変わらないので欠けにしない。
    needs_week_end_row の無い系列（allocation など）は確かめない。
    """
    if not core.needs_week_end_row:
        return []
    return [
        d.date().isoformat()
        for d in (base_day, week_end)
        if d not in core.equity.index and gross.loc[d] != 0
    ]


def regime_core_week(
    core: RegimeCoreSeries,
    base_day: pd.Timestamp,
    week_start: pd.Timestamp,
    week_end: pd.Timestamp,
) -> Optional[RegimeCoreWeek]:
    """1週の核の騰落・投資比率・約定の数・落ち込みの線を返す。記録の始まりより前の週は None。"""
    first = core.equity.index.min()
    if base_day < first:
        return None
    days = pd.bdate_range(start=first, end=week_end)
    equity = _on_days(core.equity, days)
    gross = _on_days(core.gross, days)
    in_week = (days >= base_day) & (days < week_end)
    value = equity[in_week]
    valid = value > 0
    ratio = (gross[in_week][valid] / value[valid]).dropna()
    base_value = float(equity.loc[base_day])
    end_value = float(equity.loc[week_end])
    # 評価額と同じ行のドル円を使うため、行のドル円の NaN は前の値で埋めない（日を行へ寄せるだけ）
    fx = None if core.fx is None else core.fx.reindex(days, method="ffill")
    fx_return = None
    if fx is not None and pd.notna(fx.loc[base_day]) and pd.notna(fx.loc[week_end]):
        fx_return = float(fx.loc[week_end]) / float(fx.loc[base_day]) - 1
    weekly_return = end_value / base_value - 1 if base_value > 0 else None
    missing = _missing_week_end_rows(core, gross, base_day, week_end)
    if missing:
        # 木曜以前の行を前の値で埋めた金曜で測ると、金曜の動きを落とす（#3790）
        logger.warning(
            "核の regime: 金曜の引けを判定した行が無いため週 %s の騰落を null にする: %s",
            week_end.date().isoformat(),
            missing,
        )
        weekly_return = fx_return = None
    return RegimeCoreWeek(
        weekly_return=weekly_return,
        exposure=float(ratio.mean()) if not ratio.empty else None,
        max_exposure=float(ratio.max()) if not ratio.empty else None,
        fills=sum(1 for day in core.trade_days if week_start <= day <= week_end),
        curve=equity.dropna(),
        fx=fx,
        fx_return=fx_return,
    )


def benchmark_in_core_currency(
    week: RegimeCoreWeek,
    usd_return: Optional[float],
    usd_closes: Optional[pd.Series],
) -> tuple[Optional[float], Optional[pd.Series], str]:
    """ドル建ての指数の騰落と終値の線を、核の評価額と同じ円に直して通貨の印と返す（#3710）。

    騰落は (1 + ドルの騰落) × (1 + ドル円の騰落) − 1、終値の線は各日の終値 × その日のドル円。
    前週の終わりか週の終わりのドル円が無いか、終値の線の日にドル円の無い日があれば、
    ドルのまま USD の印で返す。
    """
    if week.fx is None or week.fx_return is None:
        return usd_return, usd_closes, USD
    closes = usd_closes
    if usd_closes is not None:
        fx = week.fx.reindex(usd_closes.index)
        if fx.isna().any():
            return usd_return, usd_closes, USD
        closes = usd_closes * fx
    if usd_return is not None:
        usd_return = (1 + usd_return) * (1 + week.fx_return) - 1
    return usd_return, closes, JPY


def load_regime_core() -> Optional[RegimeCoreSeries]:
    """本番の regime_leverage_log を読む。読めなければ None（us は今のファイルの行のまま）。"""
    try:
        from src.trading.regime_leverage_strategy.repository import load_regime_leverage_log

        return build_regime_core_series(load_regime_leverage_log())
    except Exception:
        logger.error("核の regime の紙の記録が読めないため us に載せない", exc_info=True)
        return None


def drop_unread_core_mark(
    result: dict[str, Any], regime_core: Optional[RegimeCoreSeries]
) -> dict[str, Any]:
    """核の記録が読めない回の結果から、us の印の欄を鍵ごと外して返す（#3669）。

    印の欄の null は「核の記録の始まりより前の週」の印なので、読めない回には書かない。
    欄の無い週は、書くときに核の値で書いた今の us の行を残し（write_week_file_unless_worse）、
    次に読めた回の fill_us_core_weeks が埋め直す。
    """
    us = result.get("markets", {}).get("us")
    if regime_core is None and isinstance(us, dict):
        us.pop(CORE_SOURCE_KEY, None)
    return result


def _null_after_fetch_failure(old_us: dict[str, Any], new_us: dict[str, Any]) -> bool:
    """計算し直した us の行が、指数の取得の失敗で null を持つなら True（#3748）。

    超過の騰落率の欄が null のときと、今の行に値のある落ち込みの欄が null になるとき。
    この週は書かず印の鍵も足さないので、次の回にもう一度計算し直す。
    """
    if "excess_return" in new_us and new_us["excess_return"] is None:
        return True
    return any(
        old_us.get(f"{prefix}{DRAWDOWN_KEY}") is not None
        and new_us.get(f"{prefix}{DRAWDOWN_KEY}") is None
        for prefix in DRAWDOWN_PREFIXES
    )


def _skip_null_week(name: str, old_us: dict[str, Any], new_us: dict[str, Any]) -> bool:
    """_null_after_fetch_failure なら警告を残して True を返す。"""
    if not _null_after_fetch_failure(old_us, new_us):
        return False
    logger.warning("週の成績の us の核の行が null を持つため書かず次の回に計算し直す: %s", name)
    return True


def fill_us_core_weeks(output_dir: str, compute_week: Callable[[date], dict[str, Any]]) -> None:
    """us の行に印の欄の無い週のファイルを、計算し直した us の行で埋める（#3648）。

    us 以外の市場の行と週の元手は書き換えない（元手の切り替えの前の週の jp を動かさない）。
    計算し直しても核の値が無い週は、us の行に印の欄を null で足すだけにする。
    核の値の行が指数の取得の失敗で null を持つ週は書かない（#3748）。
    """
    if not os.path.isdir(output_dir):
        return
    for name in sorted(os.listdir(output_dir)):
        if not _WEEK_FILE.match(name):
            continue
        path = os.path.join(output_dir, name)
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            us = (data.get("markets") or {}).get("us")
            if not isinstance(us, dict) or CORE_SOURCE_KEY in us:
                continue
            week_end = date.fromisoformat(data["end"])
            new_us = compute_week(week_end + timedelta(days=1))["markets"]["us"]
            if new_us.get(CORE_SOURCE_KEY) is None:
                new_us = {**us, CORE_SOURCE_KEY: None}
            elif _skip_null_week(name, us, new_us):
                continue
            data["markets"]["us"] = new_us
            write_week_file(output_dir, data)
        except Exception:
            logger.error("週の成績の us の核の埋め直し失敗: %s", name, exc_info=True)


def rewrite_us_core_weeks_in_jpy(
    output_dir: str, compute_week: Callable[[date], dict[str, Any]]
) -> None:
    """直す前にドルの指数と比べて書いた核の us の週を、円の比べに書き直す（#3730）。

    us の行が核の印で benchmark_currency の鍵の無い週だけを計算し直す。計算し直した us の行が
    核の値で JPY のときだけ us の行を置き換え、そうでなければ今の行に USD の印だけを足す。
    us 以外の市場の行・週の元手・cores の行は書き換えない。
    計算し直した行が指数の取得の失敗で null を持つ週は書かない（#3748）。
    """
    if not os.path.isdir(output_dir):
        return
    for name in sorted(os.listdir(output_dir)):
        if not _WEEK_FILE.match(name):
            continue
        path = os.path.join(output_dir, name)
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            us = (data.get("markets") or {}).get("us")
            if (
                not isinstance(us, dict)
                or us.get(CORE_SOURCE_KEY) != CORE_SOURCE
                or BENCHMARK_CURRENCY_KEY in us
            ):
                continue
            week_end = date.fromisoformat(data["end"])
            new_us = compute_week(week_end + timedelta(days=1))["markets"]["us"]
            rewritable = (
                new_us.get(CORE_SOURCE_KEY) == CORE_SOURCE
                and new_us.get(BENCHMARK_CURRENCY_KEY) == JPY
            )
            if rewritable and _skip_null_week(name, us, new_us):
                continue
            data["markets"]["us"] = new_us if rewritable else {**us, BENCHMARK_CURRENCY_KEY: USD}
            write_week_file(output_dir, data)
        except Exception:
            logger.error("週の成績の us の核の円の比べへの書き直し失敗: %s", name, exc_info=True)
