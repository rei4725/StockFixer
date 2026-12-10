"""予想の回の数と抜けた銘柄を results/prediction_coverage に残すことを確かめる（#2423）。

書き先は conftest の _isolate_results_dir が一時フォルダへ逃がす。
"""

import json
import os
from datetime import datetime
from unittest.mock import patch
from zoneinfo import ZoneInfo

from src.prediction.predict_unified import (
    BASE_PRICE_DATE_MISMATCH,
    BASE_PRICE_NO_BARS,
    BasePriceSkip,
)
from src.prediction.unified_run_summary import log_unified_prediction_summary
from src.utils.data_path_utils import get_results_dir

FIXED_NOW = datetime(2026, 12, 2, 4, 10, tzinfo=ZoneInfo("Asia/Tokyo"))
NOW_PATH = "src.prediction.unified_run_summary.now_jst"


def _read_record() -> dict:
    path = os.path.join(get_results_dir(), "prediction_coverage", "2026-12-02.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def test_results_dir_is_isolated_from_real_results() -> None:
    real = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "results"))
    assert os.path.abspath(get_results_dir()) != real


def test_stale_symbols_and_counts_are_recorded() -> None:
    with patch(NOW_PATH, return_value=FIXED_NOW):
        log_unified_prediction_summary(
            n_rows=781,
            n_total=783,
            stale_keys=[("jp", "2222"), ("jp", "1111")],
            error_keys=[],
        )
    record = _read_record()
    assert record["date"] == "2026-12-02"
    section = record["production"]
    assert section["label"] == "統合モデル"
    assert section["n_predicted"] == 781
    assert section["n_total"] == 783
    assert section["n_stale"] == 2
    assert section["n_error"] == 0
    assert section["n_other"] == 0
    assert section["stale_symbols"] == [
        {"market": "jp", "symbol": "1111"},
        {"market": "jp", "symbol": "2222"},
    ]
    assert section["error_symbols"] == []
    assert "recorded_at" in section


def test_production_and_challenger_sections_both_remain() -> None:
    with patch(NOW_PATH, return_value=FIXED_NOW):
        log_unified_prediction_summary(781, 783, [("jp", "1111"), ("jp", "2222")], [])
        log_unified_prediction_summary(
            779,
            783,
            [("jp", "1111"), ("jp", "2222")],
            [("us", "MSFT")],
            label="challenger 統合モデル",
        )
    record = _read_record()
    assert set(record) >= {"production", "challenger"}
    assert record["production"]["n_predicted"] == 781
    assert record["production"]["error_symbols"] == []
    assert record["challenger"]["label"] == "challenger 統合モデル"
    assert record["challenger"]["n_predicted"] == 779
    assert record["challenger"]["n_other"] == 1
    assert record["challenger"]["error_symbols"] == [{"market": "us", "symbol": "MSFT"}]


def test_other_symbols_are_the_rest_when_predicted_keys_given() -> None:
    all_keys = [("us", "AAPL"), ("jp", "1111"), ("us", "MSFT"), ("jp", "7203")]
    with patch(NOW_PATH, return_value=FIXED_NOW):
        log_unified_prediction_summary(
            n_rows=1,
            n_total=len(all_keys),
            stale_keys=[("jp", "1111")],
            error_keys=[("us", "MSFT")],
            all_keys=all_keys,
            predicted_keys=[("jp", "7203")],
        )
    section = _read_record()["production"]
    assert section["other_symbols"] == [{"market": "us", "symbol": "AAPL"}]
    assert section["n_other"] == 1
    assert len(section["other_symbols"]) == section["n_other"]


def test_other_symbols_key_absent_without_predicted_keys() -> None:
    with patch(NOW_PATH, return_value=FIXED_NOW):
        log_unified_prediction_summary(1, 4, [("jp", "1111")], [("us", "MSFT")])
    section = _read_record()["production"]
    assert "other_symbols" not in section
    assert section["n_other"] == 1


def test_base_price_skips_are_recorded_in_market_symbol_order() -> None:
    skips = [
        BasePriceSkip(
            market="us",
            symbol="LMT",
            reason=BASE_PRICE_DATE_MISMATCH,
            bar_day="2026-12-07",
            feature_day="2026-12-08",
        ),
        BasePriceSkip(market="us", symbol="AES", reason=BASE_PRICE_NO_BARS),
    ]
    with patch(NOW_PATH, return_value=FIXED_NOW):
        log_unified_prediction_summary(
            n_rows=1,
            n_total=3,
            stale_keys=[],
            error_keys=[],
            all_keys=[("us", "AES"), ("us", "LMT"), ("us", "AAPL")],
            predicted_keys=[("us", "AAPL")],
            base_price_skips=skips,
        )
    section = _read_record()["production"]
    assert section["base_price_skips"] == [
        {
            "market": "us",
            "symbol": "AES",
            "reason": BASE_PRICE_NO_BARS,
            "bar_day": "",
            "feature_day": "",
        },
        {
            "market": "us",
            "symbol": "LMT",
            "reason": BASE_PRICE_DATE_MISMATCH,
            "bar_day": "2026-12-07",
            "feature_day": "2026-12-08",
        },
    ]
    assert section["other_symbols"] == [
        {"market": "us", "symbol": "AES"},
        {"market": "us", "symbol": "LMT"},
    ]


def test_base_price_skips_key_absent_when_not_given() -> None:
    with patch(NOW_PATH, return_value=FIXED_NOW):
        log_unified_prediction_summary(
            n_rows=1,
            n_total=2,
            stale_keys=[],
            error_keys=[],
            all_keys=[("us", "AES"), ("us", "AAPL")],
            predicted_keys=[("us", "AAPL")],
        )
    section = _read_record()["production"]
    assert "base_price_skips" not in section
    assert section["other_symbols"] == [{"market": "us", "symbol": "AES"}]


def test_rerun_of_same_section_overwrites() -> None:
    with patch(NOW_PATH, return_value=FIXED_NOW):
        log_unified_prediction_summary(781, 783, [("jp", "1111"), ("jp", "2222")], [])
        log_unified_prediction_summary(783, 783, [], [])
    section = _read_record()["production"]
    assert section["n_predicted"] == 783
    assert section["n_stale"] == 0
    assert section["stale_symbols"] == []


def test_write_failure_does_not_raise_and_logs_error() -> None:
    with (
        patch(NOW_PATH, return_value=FIXED_NOW),
        patch(
            "src.prediction.unified_run_summary.write_json_atomic",
            side_effect=OSError("disk full"),
        ),
        patch("src.prediction.unified_run_summary.logger.error") as error,
    ):
        log_unified_prediction_summary(781, 783, [("jp", "1111")], [])
    error.assert_called_once()


def test_broken_existing_file_is_replaced() -> None:
    target_dir = os.path.join(get_results_dir(), "prediction_coverage")
    os.makedirs(target_dir, exist_ok=True)
    with open(os.path.join(target_dir, "2026-12-02.json"), "w", encoding="utf-8") as f:
        f.write("{not json")
    with patch(NOW_PATH, return_value=FIXED_NOW):
        log_unified_prediction_summary(781, 783, [("jp", "1111")], [])
    record = _read_record()
    assert record["production"]["n_stale"] == 1


def _write_existing(text: str) -> str:
    target_dir = os.path.join(get_results_dir(), "prediction_coverage")
    os.makedirs(target_dir, exist_ok=True)
    path = os.path.join(target_dir, "2026-12-02.json")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def _assert_one_warning_and_only_current_section(text: str) -> None:
    path = _write_existing(text)
    with (
        patch(NOW_PATH, return_value=FIXED_NOW),
        patch("src.prediction.unified_run_summary.logger.warning") as warning,
    ):
        log_unified_prediction_summary(
            779, 783, [("jp", "1111")], [], label="challenger 統合モデル"
        )
    warning.assert_called_once()
    rendered = warning.call_args.args[0] % warning.call_args.args[1:]
    assert "予想の回の記録を読めず、空から書き直す" in rendered
    assert path in rendered
    record = _read_record()
    assert set(record) == {"date", "challenger"}
    assert record["date"] == "2026-12-02"
    assert record["challenger"]["n_predicted"] == 779


def test_broken_json_logs_one_warning_and_keeps_only_current_section() -> None:
    _assert_one_warning_and_only_current_section("{not json")


def test_non_dict_json_logs_one_warning_and_keeps_only_current_section() -> None:
    _assert_one_warning_and_only_current_section("[1, 2]")


def test_missing_file_logs_no_warning() -> None:
    with (
        patch(NOW_PATH, return_value=FIXED_NOW),
        patch("src.prediction.unified_run_summary.logger.warning") as warning,
    ):
        log_unified_prediction_summary(781, 783, [("jp", "1111")], [])
    warning.assert_not_called()
    assert set(_read_record()) == {"date", "production"}
