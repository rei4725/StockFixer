"""
週の最適化の結果を計算したコードの版（#3941）

最適パラメータの銘柄の行は timestamp だけを持ち、バックテストの約定やコストを直した週も、
6日以内に最適化した銘柄は前のコードで選んだ閾値と Kelly の入力のまま飛ばされていた。
行に、数字を決めるコード（OPTIMIZE_CODE_SCOPE の .py）の版を書き、週の最適化は版の違う
銘柄を飛ばさず先に計算する。測り方は index_strategies_code_version と同じ。
"""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Optional

from src.utils.logger import get_logger

logger = get_logger(__name__)

_PYTHON_DIR = Path(__file__).resolve().parents[3]
# 版を測る範囲（python/ からの相対パス）。グリッドと最良の候補の指標（grid・_pbo・metrics の
# core/stats/overfitting）、Walk-Forward とバックテストの段（pipeline の runner/features・
# walk_forward・task・backtester）、シグナル（signal_generator と domain の signal_rules・
# threshold_floor・threshold_scale・entry_horizon・feature_names）、約定とコストと建玉の
# シミュレーション（execution・execution_inputs・slippage・limit_fill・final_liquidation・
# mark_to_market・position_sizing・volatility_overlay と domain の trading_rules・
# limit_order_rules・tick_size・volatility_sizing）。順と飛ばし（batch）、保存（persistence）、
# 表と図（metrics/reporting・pipeline/reporting）、回の記録は数字を変えないので入れない
OPTIMIZE_CODE_SCOPE: tuple[str, ...] = (
    "src/backtest/optimizer/grid.py",
    "src/backtest/optimizer/_pbo.py",
    "src/backtest/metrics/core.py",
    "src/backtest/metrics/stats.py",
    "src/backtest/metrics/overfitting.py",
    "src/backtest/pipeline/runner.py",
    "src/backtest/pipeline/features.py",
    "src/backtest/walk_forward.py",
    "src/backtest/task.py",
    "src/backtest/backtester.py",
    "src/backtest/signal_generator.py",
    "src/backtest/execution.py",
    "src/backtest/execution_inputs.py",
    "src/backtest/slippage.py",
    "src/backtest/limit_fill.py",
    "src/backtest/final_liquidation.py",
    "src/backtest/mark_to_market.py",
    "src/backtest/position_sizing.py",
    "src/backtest/volatility_overlay.py",
    "src/domain/signal_rules.py",
    "src/domain/threshold_floor.py",
    "src/domain/threshold_scale.py",
    "src/domain/entry_horizon.py",
    "src/domain/feature_names.py",
    "src/domain/trading_rules.py",
    "src/domain/limit_order_rules.py",
    "src/domain/tick_size.py",
    "src/domain/volatility_sizing.py",
)
CODE_VERSION_KEY = "code_version"
UNKNOWN_VERSION = "unknown"
# 版を残す前の行の版の呼び名と、行の無い銘柄の呼び名（回の記録の数え分け）
UNRECORDED_VERSION = "unrecorded"
MISSING_ROW = "missing"


def optimize_code_version() -> str:
    """OPTIMIZE_CODE_SCOPE の .py のハッシュの先頭12桁。測れないときは unknown。

    相対パスの順に、パスと中身を sha256 に入れる。改行は LF にそろえる。
    """
    try:
        digest = hashlib.sha256()
        for rel in sorted(OPTIMIZE_CODE_SCOPE):
            digest.update(rel.encode("utf-8"))
            digest.update(b"\0")
            digest.update((_PYTHON_DIR / rel).read_bytes().replace(b"\r\n", b"\n"))
            digest.update(b"\0")
        return digest.hexdigest()[:12]
    except OSError:
        logger.error("週の最適化のコードの版を測れなかった", exc_info=True)
        return UNKNOWN_VERSION


def row_version(row: Optional[dict[str, Any]]) -> str:
    """銘柄の行の版。行が無ければ missing、版の欄が無ければ unrecorded。"""
    if row is None:
        return MISSING_ROW
    value = row.get(CODE_VERSION_KEY)
    return UNRECORDED_VERSION if value is None else str(value)


def is_other_version(row: Optional[dict[str, Any]], current: str) -> bool:
    """行の版が今の版と違うか。今の版を測れない日は違うとみなさない（日時だけで飛ばす）。"""
    if current == UNKNOWN_VERSION:
        return False
    return row_version(row) != current


def version_counts(versions: Iterable[str]) -> dict[str, int]:
    """版ごとの銘柄の数（版の名前の順）。"""
    return dict(sorted(Counter(versions).items()))
