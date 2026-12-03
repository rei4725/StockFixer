"""MarketPredictionSnapshot の定義が reporting/types.py の1つだけであることを確かめる (#2493)。

本番（query_service）は reporting の型だけを作り、知らせと API に渡す。
prediction/types.py に写しが残ると、テストが本番の作らない型で確かめてしまう。
"""

from __future__ import annotations

import re
from pathlib import Path

import src.prediction.types as prediction_types
from src.reporting.types import MarketPredictionSnapshot

_SRC_DIR = Path(__file__).resolve().parents[2] / "src"
_CLASS_DEF = re.compile(r"^\s*class\s+MarketPredictionSnapshot\b", re.MULTILINE)


def test_prediction_types_has_no_market_prediction_snapshot() -> None:
    assert not hasattr(prediction_types, "MarketPredictionSnapshot")


def test_class_defined_only_in_reporting_types() -> None:
    defined_in = sorted(
        path.relative_to(_SRC_DIR).as_posix()
        for path in _SRC_DIR.rglob("*.py")
        if _CLASS_DEF.search(path.read_text(encoding="utf-8"))
    )
    assert defined_in == ["reporting/types.py"]
    assert MarketPredictionSnapshot.__module__ == "src.reporting.types"
