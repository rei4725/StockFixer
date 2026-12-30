"""指数の流れの2つの戦略の長い期間のバックテストを、結果のファイルにまとめる（#2227）。

値動きの取得は引数の関数で受け取り（本番は週の段が yfinance の取得を渡す）、計算は
index_strategies と index_strategies_stop の関数を使う。発注・予想・学習の道からは呼ばれない。

- TQQQ が出る前の日は QQQ の騰落×3−年の費用で合成し、出た後は TQQQ の騰落を使う
- 短期債（SHY）が出る前の日は、前の日の ^IRX（年率の%）÷100÷252 を日々の利回りにする
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any, Callable, Optional

import pandas as pd

from src.backtest.index_strategies import (
    TRADING_DAYS_PER_YEAR,
    VOL_TARGET_CAP,
    DrawdownStats,
    buy_and_hold,
    drawdown_stats,
    position_changes,
    regime_exposure,
    regime_position,
    simulate_allocation,
    simulate_regime_leverage,
    synthetic_leveraged_returns,
)
from src.backtest.index_strategies_code_version import (
    CODE_VERSION_KEY,
    UNKNOWN_VERSION,
    index_strategies_code_version,
)
from src.backtest.index_strategies_stop import (
    regime_stop_exit_counts,
    simulate_regime_leverage_with_stop,
)
from src.utils.atomic_json import write_json_atomic
from src.utils.logger import get_logger

logger = get_logger(__name__)

# 取得の関数: (ticker, start, end) を受け取り、Open・High・Low・Close の列を持つ日次の表を返す
FetchFn = Callable[[str, str, str], pd.DataFrame]

# 結果のフォルダの results/ からの相対パス。週の段（書く）と表にする CLI（読む）が使う（#3125）
RESULTS_SUBDIR = os.path.join("backtest", "index_strategies")
HISTORY_START = "1999-03-10"
TICKERS = ("QQQ", "SPY", "TQQQ", "SHY", "^IRX")
TQQQ_PROXY_ANNUAL_COST = 0.0095
LEVERAGE_SWEEP = (1.0, 1.5, 2.0, 3.0)
# 日の判定・荒さの倍率・1.0 より小さいレバレッジの組（#2748）。値を選ぶための数字で、本番の値ではない
VARIANT_FIXED_LEVERAGES = (0.5, 0.75, 1.0)
VARIANT_TARGET_VOLS = (0.16, 0.18, 0.20)
VARIANT_SPEEDS = ("weekly", "daily")
# allocation の TQQQ の割合を下げた組（#3645）。値を選ぶための数字で、本番の値ではない。
# 表には今の割合（params.lev_ratio）の行も足し、strategies.allocation と並べて読めるようにする
ALLOCATION_RATIO_SWEEP = (0.2, 0.3, 0.4, 0.5, 0.6)
FRESH_DAYS = 30
# regime_tail_returns の何営業日の騰落を見るか（#3221）
TAIL_WINDOW_DAYS = 5
# 片道の売買の費用の率（#3165）。紙のレジームレバレッジ戦略のスリッページ（既定の
# REGIME_LEVERAGE_SLIPPAGE_PCT と同じ 0.001）に、紙の手数料の率 0.33% を足す。手数料の上限
# （16.5 ドル）は入れず、量の小さい建て直しでも率のまま数える（費用を多めに見る側）
PAPER_SLIPPAGE_PCT = 0.001
PAPER_COMMISSION_PCT = 0.0033
DEFAULT_ONE_WAY_COST = PAPER_SLIPPAGE_PCT + PAPER_COMMISSION_PCT
STRATEGY_KEYS = (
    "allocation",
    "regime",
    "regime_atr_stop",
    "buy_and_hold_qqq",
    "buy_and_hold_spy",
)
# 今の build_index_strategies_report が書く鍵。いちばん新しい結果のファイルに1つでも無ければ、
# 前のコードで書かれた結果とみなし、30日以内でも流し直す（#3114）
REQUIRED_REPORT_KEYS = (
    "regime_variant_sweep",
    "yearly_returns",
    "max_drawdown_period",
    "allocation_ratio_sweep",
)
_FILE_NAME = re.compile(r"^(\d{4}-\d{2}-\d{2})\.json$")


@dataclass(frozen=True)
class IndexStrategyParams:
    """計算の値。本番の値（config/settings.py）は週の段が渡す。"""

    lev_ratio: float = 0.8
    rebalance_days: int = 2 * TRADING_DAYS_PER_YEAR
    regime_symbol: str = "SPY"
    regime_leverage: float = 2.0
    atr_mult: float = 3.0
    annual_interest: float = 0.03
    one_way_cost: float = DEFAULT_ONE_WAY_COST


def _stats_dict(stats: DrawdownStats) -> dict[str, Any]:
    """成績を JSON に書ける形にする（落ち込みが無いときの Calmar の無限大は None）。"""
    out = asdict(stats)
    if not math.isfinite(out["calmar"]):
        out["calmar"] = None
    return out


def _ohlc(frame: Optional[pd.DataFrame]) -> pd.DataFrame:
    """取れた表を日の順にし、終値の無い行を除く。取れなかったら空の表を返す。"""
    if frame is None or frame.empty or "Close" not in frame.columns:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close"])
    frame = frame.dropna(subset=["Close"]).sort_index()
    frame.index = pd.DatetimeIndex(frame.index)
    return frame


def spliced_leveraged_returns(qqq_close: pd.Series, tqqq_close: pd.Series) -> pd.Series:
    """QQQ の日の並びで、TQQQ が出る前は QQQ×3−費用の合成、出た次の日からは TQQQ の騰落を返す。"""
    synthetic = synthetic_leveraged_returns(qqq_close.pct_change(), 3.0, TQQQ_PROXY_ANNUAL_COST)
    if tqqq_close.empty:
        return synthetic.fillna(0.0)
    actual = tqqq_close.pct_change().reindex(qqq_close.index)
    use_actual = (qqq_close.index > tqqq_close.index[0]) & actual.notna().to_numpy()
    return synthetic.where(~use_actual, actual).fillna(0.0)


def spliced_bond_returns(
    index: pd.DatetimeIndex, shy_close: pd.Series, irx_close: pd.Series
) -> pd.Series:
    """SHY が出る前は前の日の ^IRX からの日々の利回り、出た次の日からは SHY の騰落を返す。"""
    from_irx = (irx_close / 100 / TRADING_DAYS_PER_YEAR).reindex(index).ffill().shift(1)
    if shy_close.empty:
        return from_irx.fillna(0.0)
    actual = shy_close.pct_change().reindex(index)
    use_actual = (index > shy_close.index[0]) & actual.notna().to_numpy()
    return from_irx.where(~use_actual, actual).fillna(0.0)


def yearly_returns(equity: pd.Series) -> dict[str, float]:
    """資産の曲線から、暦の年 → その年の騰落率を返す（#2629）。

    年の騰落は、その年の最後の値を前の年の最後の値で割ったもの。最初の年は初めの日の値から、
    最後の年は終わりの日の値までの分になる。
    """
    year_end = equity.groupby(equity.index.year).last()
    base = year_end.shift(1)
    base.iloc[0] = equity.iloc[0]
    return {str(year): float(year_end[year] / base[year] - 1) for year in year_end.index}


def max_drawdown_period(equity: pd.Series) -> dict[str, Optional[str]]:
    """資産の曲線の最大の落ち込みの、山の日・谷の日・山の値に戻った日を ISO の日付で返す（#2629）。

    山は谷より前で最後に高値を付けた日。終わりまで戻らなければ recovered は None。
    落ち込みが無ければ3つとも None。drawdown_stats の最大の落ち込みと同じ谷を指す。
    """
    drawdown = 1 - equity / equity.cummax()
    if float(drawdown.max()) <= 0:
        return {"peak": None, "trough": None, "recovered": None}
    trough = drawdown.idxmax()
    before = equity.loc[:trough]
    peak = before[before >= before.max()].index[-1]
    after = equity.loc[equity.index > trough]
    back = after[after >= equity[peak]]
    return {
        "peak": peak.date().isoformat(),
        "trough": trough.date().isoformat(),
        "recovered": back.index[0].date().isoformat() if not back.empty else None,
    }


def tail_returns(equity: pd.Series) -> dict[str, Any]:
    """資産の曲線の日々の騰落の最小とその日付、5営業日の騰落の最小を返す（#3221）。

    日付は ISO の形。騰落が計れない短い曲線では、その値を None にする。
    """
    daily = equity.pct_change().dropna()
    five = equity.pct_change(TAIL_WINDOW_DAYS).dropna()
    return {
        "worst_day": float(daily.min()) if not daily.empty else None,
        "worst_day_date": daily.idxmin().date().isoformat() if not daily.empty else None,
        "worst_5day": float(five.min()) if not five.empty else None,
    }


def regime_variant_sweep(
    close: pd.Series, annual_interest: float, one_way_cost: float = 0.0
) -> list[dict[str, Any]]:
    """週と日の判定それぞれで、決まった倍率（1.0 以下）と荒さに合わせた倍率の組の成績を返す。

    荒さの倍率の行の leverage は上限（VOL_TARGET_CAP）を書く（#2748）。各行に、持つ量が
    前の日から変わった日の数（trades）と、曲線に引いた片道の費用の率を書く（#3165）。
    calmar の次に、同じ成績の戻るまでの日数（max_recovery_days）を書く（#3197）。
    """
    combos: list[tuple[float, str, Optional[float]]] = []
    for speed in VARIANT_SPEEDS:
        combos += [(lev, speed, None) for lev in VARIANT_FIXED_LEVERAGES]
        combos += [(VOL_TARGET_CAP, speed, target) for target in VARIANT_TARGET_VOLS]
    rows = []
    for leverage, speed, target in combos:
        daily = speed == "daily"
        stats = _stats_dict(
            drawdown_stats(
                simulate_regime_leverage(
                    close,
                    leverage,
                    annual_interest,
                    daily=daily,
                    target_vol=target,
                    one_way_cost=one_way_cost,
                )
            )
        )
        position = regime_position(close, leverage, daily=daily, target_vol=target)
        rows.append(
            {
                "leverage": leverage,
                "speed": speed,
                "sizing": "fixed" if target is None else "vol_target",
                "target_vol": target,
                "max_drawdown": stats["max_drawdown"],
                "cagr": stats["cagr"],
                "calmar": stats["calmar"],
                "max_recovery_days": stats["max_recovery_days"],
                "trades": int((position_changes(position) > 0).sum()),
                "one_way_cost": one_way_cost,
            }
        )
    return rows


def allocation_ratio_sweep(
    lev_returns: pd.Series,
    bond_returns: pd.Series,
    current_ratio: float,
    rebalance_days: int,
) -> list[dict[str, Any]]:
    """allocation の TQQQ の割合ごとの成績を、割合の小さい順に返す（#3645）。

    割合は ALLOCATION_RATIO_SWEEP と今の割合（current_ratio）。曲線は strategies.allocation と
    同じ simulate_allocation で作るので、今の割合の行は strategies.allocation と同じ値になる。
    """
    rows = []
    for ratio in sorted(set(ALLOCATION_RATIO_SWEEP) | {current_ratio}):
        stats = _stats_dict(
            drawdown_stats(simulate_allocation(lev_returns, bond_returns, ratio, rebalance_days))
        )
        rows.append(
            {
                "lev_ratio": ratio,
                "rebalance_days": rebalance_days,
                "max_drawdown": stats["max_drawdown"],
                "cagr": stats["cagr"],
                "calmar": stats["calmar"],
                "max_recovery_days": stats["max_recovery_days"],
            }
        )
    return rows


def regime_exposure_stats(close: pd.Series, ma_window: int = 200) -> list[dict[str, Any]]:
    """週と日の判定それぞれで、持った日の割合・入った回の数・出た回の数・1回の平均の保有日数を返す。

    regime_exposure の列から数えるだけで、曲線や成績は変えない（#3158）。入るは 0→1、出るは
    1→0 の日の数（初めの日の前は持たないとみなす）。平均の保有日数は持った営業日÷入った回の数で、
    一度も入らなければ None。
    """
    rows = []
    for speed in VARIANT_SPEEDS:
        exposure = regime_exposure(close, ma_window, daily=speed == "daily")
        held = exposure > 0
        before = held.shift(1, fill_value=False)
        entries = int((held & ~before).sum())
        held_days = int(held.sum())
        rows.append(
            {
                "speed": speed,
                "exposure": float(exposure.mean()) if len(exposure) else 0.0,
                "entries": entries,
                "exits": int((~held & before).sum()),
                "avg_holding_days": held_days / entries if entries else None,
            }
        )
    return rows


def _first_date(frame: pd.DataFrame) -> Optional[str]:
    return frame.index[0].date().isoformat() if not frame.empty else None


def build_index_strategies_report(
    fetch: FetchFn,
    start: str,
    end: str,
    params: IndexStrategyParams = IndexStrategyParams(),
) -> dict[str, Any]:
    """値動きを取り、戦略ごとの年率・最大の落ち込み・戻るまでの日数・Calmar をまとめて返す。

    Raises:
        ValueError: QQQ・SPY・レジームの銘柄の値動きが取れないか、重なる日が2日未満のとき
    """
    tickers = TICKERS + (() if params.regime_symbol in TICKERS else (params.regime_symbol,))
    frames = {ticker: _ohlc(fetch(ticker, start, end)) for ticker in tickers}
    for required in ("QQQ", "SPY", params.regime_symbol):
        if frames[required].empty:
            raise ValueError(f"{required} の値動きが取れない")
    index = frames["QQQ"].index.intersection(frames["SPY"].index)
    index = index.intersection(frames[params.regime_symbol].index)
    if len(index) < 2:
        raise ValueError(f"QQQ と SPY の重なる日が足りない（{len(index)} 日）")

    qqq = frames["QQQ"]["Close"].reindex(index)
    spy = frames["SPY"]["Close"].reindex(index)
    regime_ohlc = frames[params.regime_symbol].reindex(index)
    lev_returns = spliced_leveraged_returns(qqq, frames["TQQQ"]["Close"])
    bond_returns = spliced_bond_returns(index, frames["SHY"]["Close"], frames["^IRX"]["Close"])

    # 戦略の表と倍率の表は、この2つの関数だけで曲線を作る（同じ条件の曲線にするため。#3103）
    def regime_curve(leverage: float) -> pd.Series:
        return simulate_regime_leverage(
            regime_ohlc["Close"],
            leverage,
            params.annual_interest,
            one_way_cost=params.one_way_cost,
        )

    def regime_stop_curve(leverage: float) -> pd.Series:
        return simulate_regime_leverage_with_stop(
            regime_ohlc,
            leverage,
            params.atr_mult,
            params.annual_interest,
            one_way_cost=params.one_way_cost,
        )

    curves = {
        "allocation": simulate_allocation(
            lev_returns, bond_returns, params.lev_ratio, params.rebalance_days
        ),
        "regime": regime_curve(params.regime_leverage),
        "regime_atr_stop": regime_stop_curve(params.regime_leverage),
        "buy_and_hold_qqq": buy_and_hold(qqq),
        "buy_and_hold_spy": buy_and_hold(spy),
    }
    strategies = {key: drawdown_stats(curve) for key, curve in curves.items()}
    sweep = []
    tails = []
    for leverage in LEVERAGE_SWEEP:
        plain_curve = regime_curve(leverage)
        stopped_curve = regime_stop_curve(leverage)
        plain = drawdown_stats(plain_curve)
        stopped = drawdown_stats(stopped_curve)
        tails.append(
            {
                "leverage": leverage,
                "regime": tail_returns(plain_curve),
                "regime_atr_stop": tail_returns(stopped_curve),
            }
        )
        sweep.append(
            {
                "leverage": leverage,
                "max_drawdown": plain.max_drawdown,
                "atr_stop_max_drawdown": stopped.max_drawdown,
                "regime": _stats_dict(plain),
                "regime_atr_stop": _stats_dict(stopped),
            }
        )
    return {
        "period": {
            "requested_start": start,
            "requested_end": end,
            "start": index[0].date().isoformat(),
            "end": index[-1].date().isoformat(),
            "trading_days": len(index),
        },
        "rows": {ticker: len(frame) for ticker, frame in frames.items()},
        "synthesis": {
            "leveraged": (
                f"TQQQ の初日（{_first_date(frames['TQQQ'])}）までは QQQ の日次の騰落×3−"
                f"年{TQQQ_PROXY_ANNUAL_COST:.2%}、その後は TQQQ の騰落"
            ),
            "bond": (
                f"SHY の初日（{_first_date(frames['SHY'])}）までは前の日の ^IRX÷100÷"
                f"{TRADING_DAYS_PER_YEAR}、その後は SHY の騰落"
            ),
            "regime": (
                f"{params.regime_symbol} の週の最後の終値と200日線で決め、次の営業日から持つ。"
                f"借りた分に年{params.annual_interest:.2%}の金利"
            ),
            "regime_atr_stop": (
                f"regime に、入る日の終値−{params.atr_mult}×ATR14 の初期損切りを足す"
                "（寄りが線より下なら始値で出る）"
            ),
        },
        "params": asdict(params),
        "strategies": {key: _stats_dict(strategies[key]) for key in STRATEGY_KEYS},
        "regime_leverage_sweep": sweep,
        "regime_variant_sweep": regime_variant_sweep(
            regime_ohlc["Close"], params.annual_interest, params.one_way_cost
        ),
        "yearly_returns": {key: yearly_returns(curves[key]) for key in STRATEGY_KEYS},
        "max_drawdown_period": {key: max_drawdown_period(curves[key]) for key in STRATEGY_KEYS},
        "regime_exposure_stats": regime_exposure_stats(regime_ohlc["Close"]),
        "regime_tail_returns": tails,
        "regime_atr_stop_exits": regime_atr_stop_exits(regime_ohlc, params.atr_mult),
        "allocation_ratio_sweep": allocation_ratio_sweep(
            lev_returns, bond_returns, params.lev_ratio, params.rebalance_days
        ),
        # 数字を決めるコードの版。鮮度の判定と回ごとの表が見る（#3930）
        CODE_VERSION_KEY: index_strategies_code_version(),
    }


def regime_atr_stop_exits(ohlc: pd.DataFrame, atr_mult: float) -> dict[str, Any]:
    """損切りつきの形の、atr_mult での入った回・出方ごとの回・持った日の割合を返す（#3238）。"""
    counts = regime_stop_exit_counts(ohlc, atr_mult)
    return {
        "atr_mult": atr_mult,
        "entries": counts.entries,
        "stop_exits": counts.stop_exits,
        "regime_exits": counts.regime_exits,
        "same_day_reentries": counts.same_day_reentries,
        "exposure": counts.exposure,
    }


def latest_report_date(output_dir: str) -> Optional[date]:
    """output_dir の YYYY-MM-DD.json のうち、いちばん新しい日付を返す（無ければ None）。"""
    if not os.path.isdir(output_dir):
        return None
    dates = []
    for name in os.listdir(output_dir):
        match = _FILE_NAME.match(name)
        if match:
            try:
                dates.append(date.fromisoformat(match.group(1)))
            except ValueError:
                logger.warning("結果のファイルの名前の日付が読めない: %s", name)
    return max(dates) if dates else None


def _load_report(path: str) -> Optional[dict[str, Any]]:
    """結果のファイルを読み、JSON の辞書なら返す。読めないか辞書でなければ None。"""
    try:
        with open(path, encoding="utf-8") as f:
            content = json.load(f)
    except (OSError, ValueError):
        logger.warning("結果のファイルが読めないので流し直す: %s", path, exc_info=True)
        return None
    if not isinstance(content, dict):
        logger.warning("結果のファイルの中身が辞書でないので流し直す: %s", path)
        return None
    return content


def _has_required_keys(content: dict[str, Any], path: str) -> bool:
    """REQUIRED_REPORT_KEYS が全部あれば True。"""
    missing = [key for key in REQUIRED_REPORT_KEYS if key not in content]
    if missing:
        logger.info("結果のファイルに今のコードの書く鍵が無いので流し直す: %s %s", path, missing)
        return False
    return True


def _has_current_code_version(content: dict[str, Any], path: str) -> bool:
    """ファイルの code_version が今のコードの版と同じなら True（#3930）。

    版の無い（版を残す前の）ファイル、版が違うファイル、今の版を測れないときは False。
    """
    current = index_strategies_code_version()
    written = content.get(CODE_VERSION_KEY)
    if current == UNKNOWN_VERSION or written != current:
        logger.info(
            "結果のファイルのコードの版が今の版と違うので流し直す: %s 書いた版=%s 今の版=%s",
            path,
            written,
            current,
        )
        return False
    return True


def _differing_inputs(
    content: dict[str, Any],
    params: Optional[IndexStrategyParams],
    requested_start: Optional[str],
) -> list[str]:
    """ファイルの計算の値と期間の頭のうち、今の値と違う鍵を返す（渡さなかったものは比べない。#3164）。"""
    differing: list[str] = []
    if params is not None:
        written = content.get("params")
        written = written if isinstance(written, dict) else {}
        current = asdict(params)
        keys = sorted(set(current) | set(written))
        differing += [f"params.{k}" for k in keys if written.get(k) != current.get(k)]
    if requested_start is not None:
        period = content.get("period")
        written_start = period.get("requested_start") if isinstance(period, dict) else None
        if written_start != requested_start:
            differing.append("period.requested_start")
    return differing


def is_report_fresh(
    output_dir: str,
    today: date,
    fresh_days: int = FRESH_DAYS,
    params: Optional[IndexStrategyParams] = None,
    requested_start: Optional[str] = None,
) -> bool:
    """いちばん新しいファイルが fresh_days 日以内で、今のコードの書く鍵が全部あり、
    code_version が今のコードの版と同じなら True（版の無い古いファイルは流し直す側。#3930）。

    params・requested_start を渡すと、ファイルの params と period.requested_start が
    今の値と同じときだけ True にする（鍵の無い古いファイルは流し直す側。#3164）。
    """
    latest = latest_report_date(output_dir)
    if latest is None or (today - latest).days > fresh_days:
        return False
    path = os.path.join(output_dir, f"{latest.isoformat()}.json")
    content = _load_report(path)
    if content is None or not _has_required_keys(content, path):
        return False
    if not _has_current_code_version(content, path):
        return False
    differing = _differing_inputs(content, params, requested_start)
    if differing:
        logger.info("結果のファイルの計算の値が今の値と違うので流し直す: %s %s", path, differing)
        return False
    return True


def write_index_strategies_report(report: dict[str, Any], as_of: date, output_dir: str) -> str:
    """結果を output_dir/YYYY-MM-DD.json に書き、そのパスを返す。"""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{as_of.isoformat()}.json")
    write_json_atomic(path, {"as_of": as_of.isoformat(), **report})
    logger.info("指数の流れの戦略の長い期間のバックテストを書いた: %s", path)
    return path
