"""採点の付け直しが、実績の空の行と予想の変化率が -1 の行を見ずに外すテスト（#3269）。

外した行は付け直さず保存も変えないこと、記録の loaded と seen が分かれることを、
DB に行と足を置いて rescore_fixed_bars を流して確かめる。
"""

import json
import math
from pathlib import Path

import pandas as pd

from src.prediction.db import load_prediction_accuracy, save_prediction_accuracy
from src.utils.data_path_utils import get_results_dir
from src.utils.db._bulk import bulk_insert
from src.utils.db._connection import _db_connection

_PREDICTED_AT = "20261117_224500"
_SKIPPED_NONE = {"足なし": 0, "基準の足が合わない": 0, "記録待ちの分割の段差": 0}


def _bars(symbol, closes):
    df = pd.DataFrame(
        [
            {
                "market": "us",
                "symbol": symbol,
                "ticker": symbol,
                "timeframe": "1d",
                "ts": pd.Timestamp(day),
                "close": close,
            }
            for day, close in closes.items()
        ]
    )
    with _db_connection() as con:
        bulk_insert(con, "market_data_raw", df, columns=list(df.columns))


def _save_row(symbol, predicted_price, predicted_ratio, actual_price, actual_ratio, match):
    save_prediction_accuracy(
        [
            {
                "market": "us",
                "symbol": symbol,
                "model_name": "production",
                "predicted_at": _PREDICTED_AT,
                "horizon": 1,
                "predicted_price": predicted_price,
                "actual_price": actual_price,
                "predicted_ratio": predicted_ratio,
                "actual_ratio": actual_ratio,
                "direction_match": match,
            }
        ]
    )


def _row(symbol):
    df = load_prediction_accuracy(symbol=symbol, horizon=1, model_name="production", limit=0)
    assert len(df) == 1
    return df.iloc[0].to_dict()


def _rescore():
    from src.prediction.accuracy_rescore import rescore_fixed_bars

    return rescore_fixed_bars(model_name="production")


def _read_only_record():
    record_dir = Path(get_results_dir()) / "accuracy_rescore"
    paths = sorted(record_dir.glob("*.json")) if record_dir.is_dir() else []
    assert len(paths) == 1
    return json.loads(paths[0].read_text(encoding="utf-8"))


def _put_fixable_row(symbol):
    """付け直す行（基準の足 100 が合い、保存した実績 101 と今の足 98 が違う）"""
    _bars(symbol, {"2026-11-17": 100.0, "2026-11-18": 98.0})
    _save_row(symbol, 101.0, 0.01, 101.0, 0.01, True)


def test_null_actual_row_is_not_rescored_and_seen_is_smaller():
    """実績が空の行（記録待ちの分割）は見ずに外し、保存も変えず、seen が loaded より1小さいこと"""
    _put_fixable_row("OKN")
    # 足は付け直せる形に置く（外さなければ実績 98 で付け直される行）
    _bars("NULLACT", {"2026-11-17": 100.0, "2026-11-18": 98.0})
    _save_row("NULLACT", 101.0, 0.01, None, None, None)
    before = _row("NULLACT")

    assert _rescore() == 1

    after = _row("NULLACT")
    assert after["actual_price"] is None or math.isnan(after["actual_price"])
    assert after["checked_at"] == before["checked_at"]
    assert after["predicted_price"] == 101.0
    assert after["predicted_ratio"] == 0.01
    assert _row("OKN")["actual_price"] == 98.0

    data = _read_only_record()
    assert data["loaded"] == 2
    assert data["seen"] == 1
    assert data["fixed"] == 1
    assert data["skipped"] == _SKIPPED_NONE
    assert data["base_mismatch_rows"] == []


def test_ratio_minus_one_row_is_not_rescored_and_seen_is_smaller():
    """予想の変化率が -1 の行（予想の時の値段を戻せない）は見ずに外し、保存も変えないこと"""
    _put_fixable_row("OKR")
    _bars("RATIOM1", {"2026-11-17": 100.0, "2026-11-18": 98.0})
    _save_row("RATIOM1", 0.0, -1.0, 101.0, 0.01, False)
    before = _row("RATIOM1")

    assert _rescore() == 1

    after = _row("RATIOM1")
    assert after["actual_price"] == 101.0
    assert after["actual_ratio"] == 0.01
    assert after["checked_at"] == before["checked_at"]
    assert _row("OKR")["actual_price"] == 98.0

    data = _read_only_record()
    assert data["loaded"] == 2
    assert data["seen"] == 1
    assert data["fixed"] == 1
    # 外した行は足なし・基準の足が合わないのどちらにも数えない
    assert data["skipped"] == _SKIPPED_NONE
    assert data["base_mismatch_rows"] == []


def test_both_skipped_rows_only_returns_zero():
    """外す行しか無い回は、付け直し0件・seen=0 で記録を書くこと"""
    _bars("NULLB", {"2026-11-17": 100.0, "2026-11-18": 98.0})
    _save_row("NULLB", 101.0, 0.01, None, None, None)
    _bars("RATIOB", {"2026-11-17": 100.0, "2026-11-18": 98.0})
    _save_row("RATIOB", 0.0, -1.0, 101.0, 0.01, False)

    assert _rescore() == 0

    data = _read_only_record()
    assert data["loaded"] == 2
    assert data["seen"] == 0
    assert data["fixed"] == 0
    assert data["skipped"] == _SKIPPED_NONE
