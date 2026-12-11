"""ユニットテスト: 据え置いた指値の SELL の有効な日の引けた足がもう出ているはずか（#3029）"""

from datetime import date, datetime

from src.trading.execution.held_bar_due import held_bar_should_be_closed

_PREDICTED = "20261208_183000"


def test_morning_order_of_previous_day_should_have_closed_bar():
    # 12-09 8:50 JST に出た注文は、12-10 の朝には 12-09 の引けた足があるはず
    assert held_bar_should_be_closed(_PREDICTED, datetime(2026, 12, 8, 23, 50), date(2026, 12, 10))


def test_order_after_previous_close_has_no_closed_bar_yet():
    # 12-09 16:30 JST に出た注文の有効な日は 12-10（今日）
    assert not held_bar_should_be_closed(
        _PREDICTED, datetime(2026, 12, 9, 7, 30), date(2026, 12, 10)
    )


def test_order_of_today_has_no_closed_bar_yet():
    assert not held_bar_should_be_closed(
        _PREDICTED, datetime(2026, 12, 9, 23, 50), date(2026, 12, 10)
    )


def test_order_on_weekend_becomes_valid_on_next_business_day():
    # 土曜（12-05）に出た注文の有効な日は月曜（12-07）。月曜の朝はまだ引けた足が無い
    created = datetime(2026, 12, 5, 0, 0)
    assert not held_bar_should_be_closed("20261204_183000", created, date(2026, 12, 7))
    assert held_bar_should_be_closed("20261204_183000", created, date(2026, 12, 8))


def test_order_on_market_holiday_becomes_valid_on_next_business_day():
    # 2027-01-01〜03 は東証の休み。12-31 も休みで、1-04 が有効な日
    created = datetime(2026, 12, 31, 0, 0)
    assert not held_bar_should_be_closed("20261230_183000", created, date(2027, 1, 4))
    assert held_bar_should_be_closed("20261230_183000", created, date(2027, 1, 5))


def test_signal_date_after_created_date_moves_valid_day():
    # シグナルの日の足は使わない。12-09 の朝に 12-09 のシグナルで出た注文の有効な日は 12-10
    created = datetime(2026, 12, 8, 23, 50)
    assert not held_bar_should_be_closed("20261209_080000", created, date(2026, 12, 10))


def test_missing_created_at_is_not_required():
    assert not held_bar_should_be_closed(_PREDICTED, None, date(2026, 12, 10))
