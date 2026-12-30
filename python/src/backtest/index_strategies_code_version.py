"""
指数の流れの戦略の長い測りのコードの版（#3930）

計算を直しても、30日以内の結果のファイルが前のコードの数字のまま新しいとみなされていた。
結果の JSON に、数字を決めるコード（INDEX_STRATEGIES_CODE_SCOPE の .py）の版を書き、
鮮度の判定と回ごとの表がその版を見る。測り方は walk_forward_code_version と同じ。
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from src.utils.logger import get_logger

logger = get_logger(__name__)

_PYTHON_DIR = Path(__file__).resolve().parents[2]
# 版を測る範囲（python/ からの相対パス）。曲線と成績を作る計算（drawdown_stats・
# simulate_* は index_strategies.py、損切りは index_strategies_stop.py）と、合成・表を
# まとめる index_strategies_report.py。書き出しの道具や週の段は数字を変えないので入れない
INDEX_STRATEGIES_CODE_SCOPE: tuple[str, ...] = (
    "src/backtest/index_strategies.py",
    "src/backtest/index_strategies_stop.py",
    "src/backtest/index_strategies_report.py",
)
CODE_VERSION_KEY = "code_version"
UNKNOWN_VERSION = "unknown"


def index_strategies_code_version() -> str:
    """INDEX_STRATEGIES_CODE_SCOPE の .py のハッシュの先頭12桁。測れないときは unknown。

    相対パスの順に、パスと中身を sha256 に入れる。改行は LF にそろえる。
    """
    try:
        digest = hashlib.sha256()
        for rel in sorted(INDEX_STRATEGIES_CODE_SCOPE):
            digest.update(rel.encode("utf-8"))
            digest.update(b"\0")
            digest.update((_PYTHON_DIR / rel).read_bytes().replace(b"\r\n", b"\n"))
            digest.update(b"\0")
        return digest.hexdigest()[:12]
    except OSError:
        logger.error("指数の流れの戦略のコードの版を測れなかった", exc_info=True)
        return UNKNOWN_VERSION
