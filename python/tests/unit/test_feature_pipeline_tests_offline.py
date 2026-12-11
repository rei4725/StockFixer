"""特徴量の道のテストが、外の取得（yf_client.ticker_history・download）に行かずに通ることを確かめる（Issue #3013・#3023）。

ticker_history と download を例外を投げる形に差し替えてテストを unittest で流し、エラーも失敗も無く、
どちらも1回も呼ばれないことを見る。外の取得が落ちた日に CI が赤になる抜けを戻さないため。
pytest が unittest のクラスを二重に集めないよう、クラスはリストの中にだけ置く。
"""

import unittest
from unittest.mock import patch

import pytest
import tests.unit.test_data_pipeline as data_pipeline_tests
import tests.unit.test_data_source as data_source_tests

_SAVE = data_pipeline_tests.TestSaveStockDataWithFeatures

_CASES = [
    (data_pipeline_tests.TestFetchStockDataWithFeatures, "test_full_fetch_returns_features_tuple"),
    (data_pipeline_tests.TestFetchStockDataWithFeatures, "test_cache_hit_skips_api_call"),
    (
        data_source_tests.TestPipelineWithMockDataSource,
        "test_pipeline_uses_mock_data_source_instead_of_real_api",
    ),
    (
        data_source_tests.TestPipelineWithMockDataSource,
        "test_pipeline_without_data_source_calls_default",
    ),
    (_SAVE, "test_saves_features_and_y_column_to_db"),
    (_SAVE, "test_us_market_encoded_is_zero"),
    (_SAVE, "test_jp_market_encoded_is_one"),
    (_SAVE, "test_rerun_overwrites_without_duplicating_rows"),
]


@pytest.mark.parametrize(("case", "method"), _CASES, ids=[method for _, method in _CASES])
def test_passes_without_ticker_history(case, method):
    result = unittest.TestResult()
    with (
        patch(
            "src.market_data.yf_client.ticker_history",
            side_effect=RuntimeError("network blocked"),
        ) as blocked,
        patch(
            "src.market_data.yf_client.download",
            side_effect=RuntimeError("network blocked"),
        ) as blocked_download,
    ):
        case(method).run(result)

    problems = [text for _, text in result.errors + result.failures]
    assert problems == []
    assert result.testsRun == 1
    assert blocked.call_count == 0
    assert blocked_download.call_count == 0
