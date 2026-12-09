"""市場の番号（market_encoded）が domain/market_codes.py の表から読まれているか（#2903）"""

from unittest.mock import patch

import pandas as pd
import pytest
from tests.unit.test_data_pipeline import _TmpDbTestCase

from src.domain.market_codes import MARKET_CODES
from src.market_data import pipeline
from src.market_data.pipeline import fetch_stock_data_with_features
from src.prediction import unified_ensemble
from src.prediction.unified_ensemble import feature_row


def test_market_codes_table_values() -> None:
    assert MARKET_CODES == {"us": 0, "jp": 1}


def test_modules_read_the_domain_table() -> None:
    # 同じ値を手で持つのではなく、表そのものを読む
    assert pipeline.MARKET_CODES is MARKET_CODES
    assert unified_ensemble.MARKET_CODES is MARKET_CODES


@pytest.mark.parametrize("market, expected", [("us", 0), ("jp", 1), ("xx", 0)])
def test_feature_row_fills_market_encoded_from_table(market: str, expected: int) -> None:
    df = pd.DataFrame({"close": [1.0, 2.0], "y": [0.1, 0.2], "symbol": ["A", "A"]})
    row = feature_row(df, -1, market)
    assert row["market_encoded"].iloc[0] == expected


def test_feature_row_keeps_existing_market_encoded() -> None:
    df = pd.DataFrame({"close": [1.0, 2.0], "market_encoded": [1, 1]})
    row = feature_row(df, -1, "us")
    assert row["market_encoded"].iloc[0] == 1


class TestPipelineMarketEncoded(_TmpDbTestCase):
    """stock_features に書く行の market_encoded が表の値になる"""

    def _fetch(self, market: str) -> pd.DataFrame:
        with (
            patch("src.market_data.pipeline.save_raw_ohlcv"),
            patch("src.market_data.pipeline.get_stock_data", return_value=self._make_ohlcv(60)),
            patch("src.market_data.pipeline.should_fetch_fresh_data", return_value=True),
            patch("src.market_data.pipeline.get_raw_ohlcv_from_db", return_value=None),
        ):
            result = fetch_stock_data_with_features(
                market=market, symbol="AAPL", start_date="2023-01-01", end_date="2023-03-31"
            )
        assert result is not None
        return result[2]

    def test_known_markets_use_table(self) -> None:
        for market, code in MARKET_CODES.items():
            data = self._fetch(market)
            self.assertTrue((data["market_encoded"] == code).all())

    def test_unknown_market_is_minus_one(self) -> None:
        data = self._fetch("xx")
        self.assertTrue((data["market_encoded"] == -1).all())
