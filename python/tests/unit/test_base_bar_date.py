"""base_bar_date（採点の基準の日と分割の倍率）の部品のテスト"""

from datetime import datetime

import pytest

from src.prediction.base_bar_date import (
    _actual_ratio_and_match,
    _base_bar_date,
    _split_adjust_scale,
)


@pytest.mark.parametrize(
    ("predicted_at", "market", "expected"),
    [
        # jp の引けは 15:30 JST = 06:30 UTC。引けちょうどはその日
        pytest.param("20261124_063000", "jp", datetime(2026, 11, 24), id="jp-at-close"),
        # 11-23 は祝日だが、営業日には丸めない
        pytest.param("20261124_062959", "jp", datetime(2026, 11, 23), id="jp-before-close"),
        # us の冬時間の引けは 21:00 UTC
        pytest.param("20261124_210000", "us", datetime(2026, 11, 24), id="us-winter-at-close"),
        pytest.param("20261124_205959", "us", datetime(2026, 11, 23), id="us-winter-before-close"),
        # 夏時間の引け（20:00 UTC）は過ぎているが、冬時間ではまだ引けていない
        pytest.param(
            "20261124_203000", "us", datetime(2026, 11, 23), id="us-winter-past-dst-close"
        ),
        # us の夏時間の引けは 20:00 UTC
        pytest.param("20260715_200000", "us", datetime(2026, 7, 15), id="us-summer-at-close"),
        pytest.param("20260715_195959", "us", datetime(2026, 7, 14), id="us-summer-before-close"),
        # 市場が不明・時刻が読めないときは UTC の日付
        pytest.param("20261124_000000", "xx", datetime(2026, 11, 24), id="unknown-market"),
        pytest.param("20261124", "jp", datetime(2026, 11, 24), id="jp-no-time"),
        pytest.param("20261124", "us", datetime(2026, 11, 24), id="us-no-time"),
        pytest.param("20261124_xxxxxx", "jp", datetime(2026, 11, 24), id="jp-bad-time"),
        pytest.param("20261124_xxxxxx", "us", datetime(2026, 11, 24), id="us-bad-time"),
    ],
)
def test_base_bar_date(predicted_at: str, market: str, expected: datetime) -> None:
    assert _base_bar_date(predicted_at, market) == expected


@pytest.mark.parametrize("market", ["jp", "us", "xx"])
def test_base_bar_date_unreadable_date_raises(market: str) -> None:
    with pytest.raises(ValueError):
        _base_bar_date("invalid", market)


@pytest.mark.parametrize(
    ("current_price", "base_close", "expected"),
    [
        pytest.param(1000.0, 1300.0, 1.0, id="gap-tolerance-edge"),
        pytest.param(1000.0, 1340.0, None, id="outside-split-ratio-tolerance"),
        pytest.param(1000.0, 1360.0, 1.5, id="inside-split-ratio-tolerance"),
        # 基準の終値が高い側（gap > 1）は倍率をそのまま返す
        pytest.param(1000.0, 5000.0, 5.0, id="gap-above-one"),
        # 基準の終値が低い側は逆数を返す
        pytest.param(1000.0, 200.0, 0.2, id="gap-below-one"),
        pytest.param(0.0, 1000.0, None, id="zero-current"),
        pytest.param(1000.0, 0.0, None, id="zero-base"),
        pytest.param(-1000.0, 1000.0, None, id="negative-current"),
        pytest.param(1000.0, -1000.0, None, id="negative-base"),
        pytest.param(-1000.0, -1000.0, None, id="negative-both"),
    ],
)
def test_split_adjust_scale(
    current_price: float, base_close: float, expected: float | None
) -> None:
    result = _split_adjust_scale(current_price, base_close)
    if expected is None:
        assert result is None
    else:
        assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    ("current_price", "predicted_ratio", "actual_price", "expected_ratio", "expected_match"),
    [
        # ふつうの上げ・下げの当たりと外れ
        pytest.param(100.0, 0.01, 102.0, 0.02, True, id="up-hit"),
        pytest.param(100.0, -0.01, 98.0, -0.02, True, id="down-hit"),
        pytest.param(100.0, 0.01, 98.0, -0.02, False, id="up-miss"),
        pytest.param(100.0, -0.01, 102.0, 0.02, False, id="down-miss"),
        # 予想がちょうど 0 の行は上げ側に入る
        pytest.param(100.0, 0.0, 101.0, 0.01, True, id="zero-pred-actual-up"),
        # 実績がちょうど 0 の行は上げ側に入るので、下げの予想は外れ
        pytest.param(100.0, -0.01, 100.0, 0.0, False, id="down-pred-zero-actual"),
        pytest.param(100.0, 0.0, 100.0, 0.0, True, id="zero-pred-zero-actual"),
        # 基準の値段が 0 の行は変化率も当たりも出さない
        pytest.param(0.0, 0.01, 102.0, None, None, id="zero-current-price"),
        # 予想の変化率が無い行は、変化率だけ出して当たりは出さない
        pytest.param(100.0, None, 102.0, 0.02, None, id="no-predicted-ratio"),
    ],
)
def test_actual_ratio_and_match(
    current_price: float,
    predicted_ratio: float | None,
    actual_price: float,
    expected_ratio: float | None,
    expected_match: bool | None,
) -> None:
    actual_ratio, direction_match = _actual_ratio_and_match(
        current_price, predicted_ratio, actual_price
    )
    if expected_ratio is None:
        assert actual_ratio is None
    else:
        assert actual_ratio == pytest.approx(expected_ratio)
    assert direction_match is expected_match
