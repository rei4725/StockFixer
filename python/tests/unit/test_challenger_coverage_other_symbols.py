"""challenger の予想の範囲の記録にも other_symbols を書くことを確かめる（#2956）。

書き先は conftest の _isolate_results_dir が一時フォルダへ逃がす。
"""

import json
import os
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import patch
from zoneinfo import ZoneInfo

from src.prediction.shadow_evaluation import predict_with_challenger_unified
from src.utils.data_path_utils import get_results_dir

FIXED_NOW = datetime(2026, 12, 10, 4, 10, tzinfo=ZoneInfo("Asia/Tokyo"))

ALL_KEYS = [("us", "AAA"), ("us", "BBB"), ("us", "CCC"), ("us", "DDD")]


def _fake_predict(market, symbol, model_types=None, on_stale=None):
    if symbol == "AAA":
        return SimpleNamespace(market=market, symbol=symbol)
    if symbol == "BBB":
        on_stale(market, symbol)
        return None
    if symbol == "CCC":
        raise RuntimeError("boom")
    return None  # DDD: そのほかの理由で予想なし


def _read_record() -> dict:
    path = os.path.join(get_results_dir(), "prediction_coverage", "2026-12-10.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def test_challenger_section_records_other_symbols() -> None:
    with (
        patch(
            "src.prediction.shadow_evaluation.available_unified_challengers",
            return_value=["UnifiedStockXGBoost_challenger"],
        ),
        patch("src.prediction.predict_unified.get_cached_model"),
        patch(
            "src.prediction.predict_unified.predict_with_unified_model",
            side_effect=_fake_predict,
        ),
        patch("src.utils.db.get_active_symbols", return_value=list(ALL_KEYS)),
        patch("src.prediction.unified_run_summary.now_jst", return_value=FIXED_NOW),
    ):
        results = predict_with_challenger_unified()

    assert [(r.market, r.symbol) for r in results] == [("us", "AAA")]
    section = _read_record()["challenger"]
    assert section["n_predicted"] == 1
    assert section["n_stale"] == 1
    assert section["n_error"] == 1
    assert section["n_other"] == 1
    assert section["other_symbols"] == [{"market": "us", "symbol": "DDD"}]
    assert len(section["other_symbols"]) == section["n_other"]
    assert "base_price_skips" not in section
