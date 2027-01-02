"""
紙の週の成績（results/paper）を計算したコードの版（#3936）

計算のコードを直しても、欠けの無い前の週は計算し直さず前のコードの値のまま残り、版の違う週を
並べてもファイルから見分けられなかった。市場の行と cores.allocation の行ごとに版を書く。
行ごとに書くので、us か allocation の行だけを差し替える埋め直しでも、その行を計算した版が付く。
測り方は backtest/index_strategies_code_version と同じ（trading から backtest は import できない）。

- 版は記録だけに使う。版の違いを理由に過去の週を計算し直さない
- 落ち込みの欄だけを前の値で残す・埋める道（paper_weekly_backfill の _keep_row_drawdown と
  _filled_benchmark）では、行の版は落ち込みの欄を計算した版を表さない
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from src.trading.paper_weekly_backfill import ALLOCATION_KEY, CORES_KEY
from src.utils.logger import get_logger

logger = get_logger(__name__)

_PYTHON_DIR = Path(__file__).resolve().parents[2]
# 版を測る範囲（python/ からの相対パス）。週の成績の数字を決める計算。このモジュールは
# 数字を変えないので入れない
PAPER_WEEKLY_CODE_SCOPE: tuple[str, ...] = (
    "src/trading/allocation_strategy/equity.py",
    "src/trading/paper_cash_events.py",
    "src/trading/paper_drawdown.py",
    "src/trading/paper_equity.py",
    "src/trading/paper_equity_loaders.py",
    "src/trading/paper_equity_series.py",
    "src/trading/paper_split_holdings.py",
    "src/trading/paper_weekly_allocation.py",
    "src/trading/paper_weekly_backfill.py",
    "src/trading/paper_weekly_benchmark.py",
    "src/trading/paper_weekly_regime.py",
)
CODE_VERSION_KEY = "code_version"
UNKNOWN_VERSION = "unknown"


def paper_weekly_code_version() -> str:
    """PAPER_WEEKLY_CODE_SCOPE の .py のハッシュの先頭12桁。測れないときは unknown。

    相対パスの順に、パスと中身を sha256 に入れる。改行は LF にそろえる。
    """
    try:
        digest = hashlib.sha256()
        for rel in sorted(PAPER_WEEKLY_CODE_SCOPE):
            digest.update(rel.encode("utf-8"))
            digest.update(b"\0")
            digest.update((_PYTHON_DIR / rel).read_bytes().replace(b"\r\n", b"\n"))
            digest.update(b"\0")
        return digest.hexdigest()[:12]
    except OSError:
        logger.error("紙の週の成績のコードの版を測れなかった", exc_info=True)
        return UNKNOWN_VERSION


def with_code_version(result: dict[str, Any], version: str) -> dict[str, Any]:
    """市場の行ごとと、null でない cores.allocation の行に版を足した結果を返す。"""

    def stamped(row: Any) -> Any:
        return {**row, CODE_VERSION_KEY: version} if isinstance(row, dict) else row

    marked = dict(result)
    marked["markets"] = {market: stamped(row) for market, row in result["markets"].items()}
    cores = result.get(CORES_KEY)
    if isinstance(cores, dict) and ALLOCATION_KEY in cores:
        marked[CORES_KEY] = {**cores, ALLOCATION_KEY: stamped(cores[ALLOCATION_KEY])}
    return marked
