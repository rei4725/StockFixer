"""write_batch_to_db の特徴量の保存が落ちた枝と、失敗が2つ重なった枝のテスト（#2780）"""

import unittest
from unittest.mock import MagicMock

import pandas as pd

from src.domain.types import BatchResult
from src.market_data.batch_db_write import write_batch_to_db
from src.market_data.quality_check import QualityCheckResult, QualityIssue


def _bars() -> pd.DataFrame:
    return pd.DataFrame(
        {"Open": [1.0], "High": [1.0], "Low": [1.0], "Close": [1.0], "Volume": [100]},
        index=pd.bdate_range(start="2026-10-28", periods=1),
    )


def _success(symbol: str) -> dict:
    data = pd.DataFrame({"x": [1.0]})
    return {"market": "jp", "symbol": symbol, "data": ("jp", symbol, data, _bars(), None)}


def _step_skip(symbol: str) -> dict:
    quality = QualityCheckResult(
        market="jp",
        symbol=symbol,
        passed=True,
        issues=[QualityIssue(check="price_step", level="warning", detail="段差")],
    )
    return {
        "market": "jp",
        "symbol": symbol,
        "status": "skip",
        "raw_data": _bars(),
        "quality_result": quality,
    }


def _fail_for(bad: set, message: str):
    def _side_effect(market, symbol, *_args):
        if symbol in bad:
            raise RuntimeError(message)

    return _side_effect


class TestFeatureSaveFailure(unittest.TestCase):
    def test_feature_save_failure_only_is_failed_and_others_continue(self):
        """特徴量の保存だけが落ちた銘柄は failed に入り、error は例外の文そのもの"""
        batch = BatchResult(succeeded=[_success("BAD"), _success("OK")], failed=[], skipped=[])
        save_raw = MagicMock()
        save_features = MagicMock(side_effect=_fail_for({"BAD"}, "特徴量の書き込み断"))

        result = write_batch_to_db(batch, save_raw, save_features)

        self.assertEqual([f.symbol for f in result.failed], ["BAD"])
        self.assertEqual(result.failed[0].error, "特徴量の書き込み断")
        self.assertEqual([r["symbol"] for r in result.succeeded], ["OK"])
        self.assertEqual(result.skipped, [])
        self.assertEqual([c.args[1] for c in save_features.call_args_list], ["BAD", "OK"])
        self.assertEqual([c.args[1] for c in save_raw.call_args_list], ["BAD", "OK"])

    def test_raw_and_feature_save_failure_joins_both_reasons(self):
        """足と特徴量の両方が落ちた銘柄は failed に1件、2つの理由を ' / ' で並べる"""
        batch = BatchResult(succeeded=[_success("BAD"), _success("OK")], failed=[], skipped=[])
        save_raw = MagicMock(side_effect=_fail_for({"BAD"}, "足の書き込み断"))
        save_features = MagicMock(side_effect=_fail_for({"BAD"}, "特徴量の書き込み断"))

        result = write_batch_to_db(batch, save_raw, save_features)

        self.assertEqual([f.symbol for f in result.failed], ["BAD"])
        self.assertEqual(
            result.failed[0].error,
            "market_data_raw の保存に失敗: 足の書き込み断 / 特徴量の書き込み断",
        )
        self.assertEqual([r["symbol"] for r in result.succeeded], ["OK"])


class TestSkipDeleteAndRawSaveFailure(unittest.TestCase):
    def test_delete_and_raw_save_failure_joins_into_one_failure(self):
        """段差の銘柄で削除と足の保存の両方が落ちたら failed に1件、skipped に入らない"""
        batch = BatchResult(
            succeeded=[], failed=[], skipped=[_step_skip("5706"), _step_skip("8035")]
        )
        delete = MagicMock(side_effect=_fail_for({"5706"}, "削除断"))
        save_raw = MagicMock(side_effect=_fail_for({"5706"}, "足の書き込み断"))

        result = write_batch_to_db(
            batch,
            save_raw,
            MagicMock(),
            None,
            record_quality_issues=MagicMock(),
            delete_features=delete,
        )

        self.assertEqual([f.symbol for f in result.failed], ["5706"])
        self.assertEqual(
            result.failed[0].error,
            "段差の銘柄の stock_features の削除に失敗: 削除断"
            " / market_data_raw の保存に失敗: 足の書き込み断",
        )
        self.assertEqual([r["symbol"] for r in result.skipped], ["8035"])
        self.assertEqual(result.succeeded, [])
        self.assertEqual(delete.call_count, 2)
        self.assertEqual(save_raw.call_count, 2)


if __name__ == "__main__":
    unittest.main()
