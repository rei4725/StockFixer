"""週の最適化（グリッドサーチ）の回ごとの始まりと終わりを results/optimize_runs に残す（#2479）。

今までは回の始まり・終わり・成功とスキップとエラーの数がログの行と Discord の知らせにだけあり、
デプロイの起き直しで消えた回は何銘柄まで進んだかが読めなかった。ここでは回ごとに1件の JSON
（ファイル名は開始の UTC の時刻）を、始める前に開始の時刻・対象の数・市場ごとの残りで書き、
終わったら同じファイルに終わりの時刻と市場ごとの数とエラーの銘柄を書き足す。途中で消えた回は
終わりの欄が None のまま残る。最適化の順・飛ばし・保存・知らせ・ジョブの失敗の判定には効かない。
書けなくても例外は外に出さず、logger.error に残す。
"""

import os
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from src.utils.atomic_json import write_json_atomic
from src.utils.data_path_utils import get_results_dir
from src.utils.japan_time import isoformat_utc, now_utc, to_utc
from src.utils.logger import get_logger

logger = get_logger(__name__)

OPTIMIZE_RUN_SUBDIR = "optimize_runs"
_UNKNOWN_MARKET = "unknown"


@dataclass
class OptimizeRunRecord:
    """書き足しのために持つ、1回分の記録の置き場と中身。"""

    path: str
    payload: dict[str, Any]


def get_optimize_run_dir() -> str:
    """記録の置き場（results/optimize_runs）を返す。"""
    return os.path.join(get_results_dir(), OPTIMIZE_RUN_SUBDIR)


def _task_field(task: Any, name: str) -> Any:
    """SymbolTask と dict のどちらからも market・symbol を読む（batch.py と同じ読み方）。"""
    return getattr(task, name, None) or task[name]


def _backlog_by_market(tasks: list, skip_days: int) -> dict[str, dict[str, Any] | None]:
    """市場ごとに count_optimization_backlog を呼ぶ。読めなかった市場は None（欠け）にする。"""
    groups: dict[str, list] = {}
    for task in tasks:
        try:
            market = str(_task_field(task, "market"))
        except Exception as e:
            logger.warning(
                "週の最適化の記録: market を読めない銘柄の行を unknown に入れる: %r: %s",
                task,
                e,
                exc_info=True,
            )
            market = _UNKNOWN_MARKET
        groups.setdefault(market, []).append(task)

    backlog: dict[str, dict[str, Any] | None] = {}
    for market, market_tasks in groups.items():
        try:
            from src.backtest.optimizer.batch import count_optimization_backlog

            remaining, oldest = count_optimization_backlog(market_tasks, skip_days)
            backlog[market] = {
                "remaining": remaining,
                "oldest_optimized": oldest.isoformat() if oldest else None,
            }
        except Exception as e:
            logger.error(
                "週の最適化の記録: %s の残りの銘柄を数えられず: %s", market, e, exc_info=True
            )
            backlog[market] = None
    return backlog


def _code_version_counts(tasks: list) -> dict[str, int] | None:
    """対象の銘柄の行の版ごとの数（#3941）。読めなければ None（欠け）にする。"""
    try:
        from src.backtest.optimizer.batch import count_code_versions

        return count_code_versions(tasks)
    except Exception as e:
        logger.error("週の最適化の記録: 版ごとの銘柄の数を数えられず: %s", e, exc_info=True)
        return None


def _current_code_version() -> str | None:
    try:
        from src.backtest.optimizer.code_version import optimize_code_version

        return optimize_code_version()
    except Exception as e:
        logger.error("週の最適化の記録: 今のコードの版を測れず: %s", e, exc_info=True)
        return None


def _write(record: OptimizeRunRecord) -> bool:
    try:
        write_json_atomic(record.path, record.payload)
        return True
    except Exception as e:
        logger.error("週の最適化の回の記録を書けず: %s", e, exc_info=True)
        return False


def start_optimize_run_record(
    tasks: list,
    skip_days: int,
    out_dir: str | None = None,
    now: datetime | None = None,
) -> OptimizeRunRecord | None:
    """回の始まりを <out_dir>/<開始の UTC の時刻>.json に書き、書き足し用の記録を返す。

    始まりの書き込みが落ちても記録は返し、終わりの書き足しで書き直す。
    記録を組めなかったときだけ None を返す。例外は出さない。
    """
    try:
        started = to_utc(now) if now is not None else now_utc()
        target_dir = out_dir if out_dir is not None else get_optimize_run_dir()
        path = os.path.join(target_dir, f"{started.strftime('%Y%m%dT%H%M%SZ')}.json")
        payload: dict[str, Any] = {
            "started_at": isoformat_utc(started),
            "n_targets": len(tasks),
            "skip_days": skip_days,
            "backlog": _backlog_by_market(tasks, skip_days),
            # 今の版と、始まりの時の対象の行の版ごとの数。終わりの数は finish で足す（#3941）
            "code_version": _current_code_version(),
            "code_versions_at_start": _code_version_counts(tasks),
            "code_versions_at_finish": None,
            "finished_at": None,
            "totals": None,
            "by_market": None,
            "memory_peak": None,
        }
        record = OptimizeRunRecord(path=path, payload=payload)
        _write(record)
        return record
    except Exception as e:
        logger.error("週の最適化の回の始まりの記録を組めず: %s", e, exc_info=True)
        return None


def write_memory_peak(record: OptimizeRunRecord | None, peak: dict[str, Any]) -> bool:
    """走る間のメモリの最大と時刻（#2893）を memory_peak に入れて書き直す。例外は出さない。"""
    if record is None:
        return False
    try:
        record.payload["memory_peak"] = dict(peak)
    except Exception as e:
        logger.error("週の最適化のメモリの最大を記録に入れられず: %s", e, exc_info=True)
        return False
    return _write(record)


def _empty_counts() -> dict[str, Any]:
    return {
        "success": 0,
        "skipped_recent": 0,
        "skipped_no_features": 0,
        "error": 0,
        "error_symbols": [],
    }


def summarize_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    """結果を全体と市場ごとの数にまとめる。

    全体の数は run_weekly_optimization の完了の知らせと同じ数え方（success と skipped の他は失敗）。
    スキップの内訳は batch.py と同じく、reason が no_features の他は最適化済みに数える。
    """
    totals = {"success": 0, "skipped": 0, "failed": 0}
    by_market: dict[str, dict[str, Any]] = {}
    for r in results:
        market = str(r.get("market") or _UNKNOWN_MARKET)
        counts = by_market.setdefault(market, _empty_counts())
        status = r.get("status")
        if status == "success":
            totals["success"] += 1
            counts["success"] += 1
        elif status == "skipped":
            totals["skipped"] += 1
            if r.get("reason") == "no_features":
                counts["skipped_no_features"] += 1
            else:
                counts["skipped_recent"] += 1
        else:
            totals["failed"] += 1
            counts["error"] += 1
            counts["error_symbols"].append(str(r.get("symbol")))
    return {"totals": totals, "by_market": by_market}


def finish_optimize_run_record(
    record: OptimizeRunRecord | None,
    results: list[dict[str, Any]],
    now: datetime | None = None,
    tasks: list | None = None,
) -> str | None:
    """終わりの時刻と数を同じファイルに書き足し、書いたパスを返す（失敗したら None）。

    tasks を渡すと、終わりの時の対象の行の版ごとの数も書き足す（#3941）。
    """
    if record is None:
        return None
    try:
        finished = to_utc(now) if now is not None else now_utc()
        summary = summarize_results(results)
        record.payload["finished_at"] = isoformat_utc(finished)
        record.payload["totals"] = summary["totals"]
        record.payload["by_market"] = summary["by_market"]
        if tasks is not None:
            record.payload["code_versions_at_finish"] = _code_version_counts(tasks)
    except Exception as e:
        logger.error("週の最適化の回の終わりの記録を組めず: %s", e, exc_info=True)
        return None
    return record.path if _write(record) else None
