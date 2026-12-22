"""週の段: 指数の流れの2つの戦略の長い期間のバックテストを results/ の JSON に書く（#2227）。

土曜の週の DB の手入れの最後に呼ぶ。結果のファイルが無いか30日より古いか、
計算の値・期間の頭が今の値と違うときだけ（#3164）、
1999-03-10 からの日次の値動きを取って計算する。発注・予想・学習の道には触れない。
失敗は warning で飛ばし、週の道を止めない。
1回ごとの outcome は results/index_strategies_stage/ の日付の JSON に残す（#3348）。
"""

from __future__ import annotations

import os
from dataclasses import asdict
from datetime import date
from typing import Any, Optional

import pandas as pd

from src.backtest.index_strategies_report import RESULTS_SUBDIR
from src.utils.atomic_json import write_json_atomic
from src.utils.logger import get_logger

logger = get_logger(__name__)

# 段の1回ごとの記録の置き場（results/ の下。結果の置き場と別。#3348）
RECORD_SUBDIR = "index_strategies_stage"


def _fetch_daily(ticker: str, start: str, end: str) -> pd.DataFrame:
    """yfinance から日次の OHLC を取る（取れなければ空の表）。

    米国の引けより前に取ったときは、当日の場中の足を最後の終値にしないよう落とす（#3805）。
    """
    from src.market_data import yf_client
    from src.market_data.bar_close import drop_unclosed_bars

    frame = yf_client.download(ticker, start=start, end=end, auto_adjust=True)
    closed = drop_unclosed_bars(frame, "us")
    return frame if closed is None else closed


def _default_params():
    from config.settings import (
        ALLOCATION_STRATEGY_REBALANCE_YEARS,
        ALLOCATION_STRATEGY_TQQQ_RATIO,
        REGIME_LEVERAGE_INITIAL_STOP_ATR_MULT,
        REGIME_LEVERAGE_INTEREST_ANNUAL,
        REGIME_LEVERAGE_RATIO,
        REGIME_LEVERAGE_SLIPPAGE_PCT,
        REGIME_LEVERAGE_SYMBOL,
    )
    from src.backtest.index_strategies import TRADING_DAYS_PER_YEAR
    from src.backtest.index_strategies_report import PAPER_COMMISSION_PCT, IndexStrategyParams

    return IndexStrategyParams(
        lev_ratio=ALLOCATION_STRATEGY_TQQQ_RATIO,
        rebalance_days=ALLOCATION_STRATEGY_REBALANCE_YEARS * TRADING_DAYS_PER_YEAR,
        regime_symbol=REGIME_LEVERAGE_SYMBOL,
        regime_leverage=REGIME_LEVERAGE_RATIO,
        atr_mult=REGIME_LEVERAGE_INITIAL_STOP_ATR_MULT,
        annual_interest=REGIME_LEVERAGE_INTEREST_ANNUAL,
        # 紙のスリッページに手数料の率を足した片道の費用（#3165）
        one_way_cost=REGIME_LEVERAGE_SLIPPAGE_PCT + PAPER_COMMISSION_PCT,
    )


def _default_record_dir() -> Optional[str]:
    """本番の記録の置き場（results/index_strategies_stage）。取れなければ None。"""
    try:
        from src.utils.data_path_utils import get_results_dir

        return os.path.join(get_results_dir(), RECORD_SUBDIR)
    except Exception as e:
        logger.warning("指数の流れの戦略の段の記録の置き場を取れず: %s", e, exc_info=True)
        return None


def _write_stage_record(record_dir: str, today: date, record: dict[str, Any]) -> None:
    """段の1回を <record_dir>/<日本時間の日付>.json に書く（#3348）。失敗は warning で飛ばす。"""
    try:
        from src.utils.japan_time import isoformat_utc

        os.makedirs(record_dir, exist_ok=True)
        payload = {"date": today.isoformat(), **record, "recorded_at": isoformat_utc()}
        write_json_atomic(os.path.join(record_dir, f"{today.isoformat()}.json"), payload)
    except Exception as e:
        logger.warning("指数の流れの戦略の段の記録を書けず: %s", e, exc_info=True)


def run_index_strategies_backtest_stage(
    today: Optional[date] = None,
    fetch=None,
    output_dir: Optional[str] = None,
    record_dir: Optional[str] = None,
) -> Optional[str]:
    """結果のファイルを書いたらそのパス、流さなかったか失敗したら None を返す。例外は出さない。

    段の1回の outcome（written・fresh・failed）・書いたパス・落ちた例外の文字列・判定に渡した
    params を record_dir の日付の JSON に残す（#3348）。record_dir を渡さないときは、
    output_dir も渡さない本番の呼び出しでだけ results/index_strategies_stage に書き、
    output_dir だけを渡した呼び出し（テストなど）では記録を書かない。
    """
    record: dict[str, Any] = {"outcome": "failed", "path": None, "error": None, "params": None}
    if record_dir is None and output_dir is None:
        record_dir = _default_record_dir()
    result: Optional[str] = None
    try:
        from src.backtest.index_strategies_report import (
            HISTORY_START,
            build_index_strategies_report,
            is_report_fresh,
            write_index_strategies_report,
        )
        from src.utils.data_path_utils import get_results_dir
        from src.utils.japan_time import now_jst

        # コンテナは UTC のため、日本時間の日付でファイルの名前と古さを決める
        today = today or now_jst().date()
        output_dir = output_dir or os.path.join(get_results_dir(), RESULTS_SUBDIR)
        # 判定と計算に同じ値を渡す。値が前の結果と違えば30日以内でも流し直す（#3164）
        params = _default_params()
        record["params"] = asdict(params)
        if is_report_fresh(output_dir, today, params=params, requested_start=HISTORY_START):
            logger.info("指数の流れの戦略のバックテスト: 30日以内の結果があるので流さない")
            record["outcome"] = "fresh"
        else:
            # yfinance の end は含まないので、次の日を渡して今日までにする
            end = (pd.Timestamp(today) + pd.Timedelta(days=1)).date().isoformat()
            report = build_index_strategies_report(
                fetch or _fetch_daily, HISTORY_START, end, params
            )
            result = write_index_strategies_report(report, today, output_dir)
            record.update(outcome="written", path=result)
    except Exception as e:
        logger.warning("指数の流れの戦略のバックテストを飛ばした: %s", e, exc_info=True)
        record["error"] = f"{type(e).__name__}: {e}"
        result = None
    if record_dir is not None and today is not None:
        _write_stage_record(record_dir, today, record)
    return result
