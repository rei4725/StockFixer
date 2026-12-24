"""#1418: 本番で指値になる流動性の低い銘柄は、翌バーが指値に届いた日だけ約定する。

本番の発注（trading/execution/params.py の _choose_order_params）は、約定の前の日までの
平均出来高が少なければ引けの指値、値幅が広いだけなら寄付の指値を出す。買いは現在値＋
余裕の幅、売りは現在値−余裕の幅に置く。Backtester も同じ判定と定数で約定を決める。
寄付・引けの印は発注に渡らないので、約定はどちらも翌バーの高値・安値で判定する（#1645）。
"""

from __future__ import annotations

import pandas as pd
import pytest

from config.settings import LIMIT_ORDER_AVG_VOLUME_THRESHOLD
from src.backtest.backtester import Backtester
from src.trading.brokers.base import OrderSide
from src.trading.brokers.paper.fill import limit_fill_price

_LOW_VOLUME = LIMIT_ORDER_AVG_VOLUME_THRESHOLD / 50
_HIGH_VOLUME = LIMIT_ORDER_AVG_VOLUME_THRESHOLD * 2
# 1000 円の帯の呼値は 1 円。余裕の幅は max(1000 * 0.1%, 1) = 1 円で、買いの指値は 1001 円
_BUY_LIMIT = 1001.0
_SELL_LIMIT = 999.0


def _bt() -> Backtester:
    return Backtester(
        model_manager=None,
        signal_generator=None,
        data_loader=None,
        start_date=None,
        end_date=None,
        market="jp",
        symbol="7203",
        initial_cash=1_000_000,
        fee_rate=0.0,
        slippage=0.0,
        execution_lag=1,
    )


def _df(
    next_bars: list[tuple[float, float, float, float]], volume: float, wide: bool
) -> pd.DataFrame:
    """1000 円で動かない5本の後に next_bars（Open, High, Low, Close）を並べる。

    wide=True なら前の5本の値幅を3%にする（値幅が広い＝寄付の指値）。
    """
    half = 15.0 if wide else 0.0
    bars = [(1000.0, 1000.0 + half, 1000.0 - half, 1000.0)] * 5 + list(next_bars)
    idx = pd.date_range("2024-01-01", periods=len(bars), freq="B")
    return pd.DataFrame(
        {
            "Open": [b[0] for b in bars],
            "High": [b[1] for b in bars],
            "Low": [b[2] for b in bars],
            "Close": [b[3] for b in bars],
            "Volume": [volume] * len(bars),
        },
        index=idx,
    )


def _signal(df: pd.DataFrame, at: dict[int, int]) -> pd.Series:
    values = [at.get(i, 0) for i in range(len(df))]
    return pd.Series(values, index=df.index)


def _rows(result_df: pd.DataFrame, action: str) -> pd.DataFrame:
    if result_df.empty:
        return result_df
    return result_df[result_df["action"] == action]


class TestCloseLimitOnLowVolume:
    """出来高が少ない銘柄は引けの指値の印が付くが、約定は翌バーの高値・安値で判定する（#1645）"""

    def test_gap_up_beyond_buffer_does_not_fill_buy(self):
        df = _df(
            [(1050.0, 1060.0, 1040.0, 1050.0), (1050.0, 1050.0, 1050.0, 1050.0)], _LOW_VOLUME, False
        )
        result_df, _ = _bt().simulate_trading(df, _signal(df, {4: 1}))
        assert _rows(result_df, "buy").empty

    def test_close_within_limit_fills_buy_at_limit_price(self):
        df = _df(
            [(1050.0, 1060.0, 990.0, 1000.0), (1000.0, 1000.0, 1000.0, 1000.0)], _LOW_VOLUME, False
        )
        result_df, _ = _bt().simulate_trading(df, _signal(df, {4: 1}))
        buys = _rows(result_df, "buy")
        assert len(buys) == 1
        assert buys["price"].iloc[0] == pytest.approx(_BUY_LIMIT)
        assert buys["date"].iloc[0] == df.index[5]

    def test_intraday_low_fills_buy_even_if_close_is_above_limit(self):
        """#1645: session は発注に渡らず、紙も実口座も当日の指値。安値が届けば終値が上でも約定する"""
        df = _df(
            [(1000.0, 1060.0, 990.0, 1050.0), (1050.0, 1050.0, 1050.0, 1050.0)], _LOW_VOLUME, False
        )
        result_df, _ = _bt().simulate_trading(df, _signal(df, {4: 1}))
        buys = _rows(result_df, "buy")
        assert len(buys) == 1
        assert buys["price"].iloc[0] == pytest.approx(1000.0)  # 指値 1001 より安い始値（#3867）
        assert buys["date"].iloc[0] == df.index[5]

    def test_intraday_high_fills_sell_even_if_close_is_below_limit(self):
        """#1645: 高値が売りの指値に届けば、終値が指値より下でも約定する"""
        df = _df(
            [
                (1000.0, 1000.0, 1000.0, 1000.0),
                (1000.0, 1010.0, 940.0, 950.0),
                (950.0, 950.0, 950.0, 950.0),
            ],
            _LOW_VOLUME,
            False,
        )
        result_df, _ = _bt().simulate_trading(df, _signal(df, {4: 1, 5: -1}))
        assert len(_rows(result_df, "buy")) == 1
        sells = _rows(result_df, "sell")
        assert len(sells) == 1
        assert sells["price"].iloc[0] == pytest.approx(1000.0)  # 指値 999 より高い始値（#3867）
        assert sells["date"].iloc[0] == df.index[6]

    def test_gap_down_does_not_fill_sell_and_keeps_position(self):
        df = _df(
            [
                (1000.0, 1000.0, 1000.0, 1000.0),
                (900.0, 910.0, 890.0, 900.0),
                (900.0, 900.0, 900.0, 900.0),
            ],
            _LOW_VOLUME,
            False,
        )
        result_df, _ = _bt().simulate_trading(df, _signal(df, {4: 1, 5: -1}))
        assert len(_rows(result_df, "buy")) == 1
        assert _rows(result_df, "sell").empty
        assert len(_rows(result_df, "final_sell")) == 1


class TestOpenLimitOnWideRange:
    """値幅が広いだけの銘柄は寄付の指値。翌バーの高値・安値で判定する"""

    def test_gap_up_beyond_buffer_does_not_fill_buy(self):
        df = _df(
            [(1050.0, 1060.0, 1040.0, 1050.0), (1050.0, 1050.0, 1050.0, 1050.0)], _HIGH_VOLUME, True
        )
        result_df, _ = _bt().simulate_trading(df, _signal(df, {4: 1}))
        assert _rows(result_df, "buy").empty

    def test_low_reaching_limit_fills_buy_at_limit_price(self):
        df = _df(
            [(1050.0, 1060.0, 995.0, 1050.0), (1050.0, 1050.0, 1050.0, 1050.0)], _HIGH_VOLUME, True
        )
        result_df, _ = _bt().simulate_trading(df, _signal(df, {4: 1}))
        buys = _rows(result_df, "buy")
        assert len(buys) == 1
        assert buys["price"].iloc[0] == pytest.approx(_BUY_LIMIT)

    def test_high_reaching_limit_fills_short_at_limit_price(self):
        bt = _bt()
        bt.enable_short = True
        df = _df([(950.0, 1005.0, 940.0, 950.0), (950.0, 950.0, 950.0, 950.0)], _HIGH_VOLUME, True)
        result_df, _ = bt.simulate_trading(df, _signal(df, {4: -1}))
        shorts = _rows(result_df, "short")
        assert len(shorts) == 1
        assert shorts["price"].iloc[0] == pytest.approx(_SELL_LIMIT)


class TestFillPriceMatchesPaper:
    """#3867: 指値に届いた日の約定の値段は、紙の limit_fill_price と同じ（始値が良ければ始値）"""

    _FLAT = (1000.0, 1000.0, 1000.0, 1000.0)

    def _fill(self, action: str, bar: tuple[float, float, float, float], drop_open: bool = False):
        """action を bar で約定させ、その行を返す。売りと返済は、前の足で建ててから出す"""
        entry = {"sell": 1, "short_cover": -1}.get(action)
        side = 1 if action in ("buy", "short_cover") else -1
        bars = [bar, self._FLAT] if entry is None else [self._FLAT, bar, self._FLAT]
        df = _df(bars, _LOW_VOLUME, False)
        if drop_open:
            df = df.drop(columns="Open")
        bt = _bt()
        bt.enable_short = action in ("short", "short_cover")
        at = {4: side} if entry is None else {4: entry, 5: side}
        result_df, _ = bt.simulate_trading(df, _signal(df, at))
        return _rows(result_df, action)

    @pytest.mark.parametrize(
        "action, side, limit, bar, expected",
        [
            ("buy", OrderSide.BUY, _BUY_LIMIT, (980.0, 1010.0, 970.0, 1005.0), 980.0),
            ("buy", OrderSide.BUY, _BUY_LIMIT, (1020.0, 1030.0, 990.0, 1005.0), _BUY_LIMIT),
            (
                "short_cover",
                OrderSide.SHORT_COVER,
                _BUY_LIMIT,
                (980.0, 1010.0, 970.0, 990.0),
                980.0,
            ),
            (
                "short_cover",
                OrderSide.SHORT_COVER,
                _BUY_LIMIT,
                (1020.0, 1030.0, 990.0, 995.0),
                _BUY_LIMIT,
            ),
            ("sell", OrderSide.SELL, _SELL_LIMIT, (1020.0, 1030.0, 990.0, 995.0), 1020.0),
            ("sell", OrderSide.SELL, _SELL_LIMIT, (980.0, 1010.0, 970.0, 990.0), _SELL_LIMIT),
            ("short", OrderSide.SHORT, _SELL_LIMIT, (1020.0, 1030.0, 990.0, 995.0), 1020.0),
            ("short", OrderSide.SHORT, _SELL_LIMIT, (980.0, 1010.0, 970.0, 990.0), _SELL_LIMIT),
        ],
    )
    def test_same_price_as_paper(self, action, side, limit, bar, expected):
        paper = limit_fill_price(int(side), limit, bar[0], bar[1], bar[2])
        rows = self._fill(action, bar)
        assert paper == pytest.approx(expected)
        assert len(rows) == 1
        assert rows["price"].iloc[0] == pytest.approx(paper)

    @pytest.mark.parametrize(
        "action, bar, limit",
        [
            ("buy", (980.0, 1010.0, 970.0, 990.0), _BUY_LIMIT),
            ("sell", (1020.0, 1030.0, 990.0, 1010.0), _SELL_LIMIT),
        ],
    )
    def test_without_open_column_fills_at_limit(self, action, bar, limit):
        """始値の列が無ければ指値の値段。終値は寄りで分からないので使わない"""
        rows = self._fill(action, bar, drop_open=True)
        assert len(rows) == 1
        assert rows["price"].iloc[0] == pytest.approx(limit)

    @pytest.mark.parametrize(
        "action, bar, limit",
        [
            ("buy", (float("nan"), 1010.0, 970.0, 990.0), _BUY_LIMIT),
            ("sell", (float("nan"), 1030.0, 990.0, 1010.0), _SELL_LIMIT),
        ],
    )
    def test_missing_open_fills_at_limit(self, action, bar, limit):
        rows = self._fill(action, bar)
        assert len(rows) == 1
        assert rows["price"].iloc[0] == pytest.approx(limit)


class TestMarketOnLiquidSymbol:
    """流動性が十分な銘柄は、今までどおり翌バーの始値で約定する"""

    def test_gap_up_still_fills_at_next_open(self):
        df = _df(
            [(1050.0, 1060.0, 1040.0, 1050.0), (1050.0, 1050.0, 1050.0, 1050.0)],
            _HIGH_VOLUME,
            False,
        )
        result_df, _ = _bt().simulate_trading(df, _signal(df, {4: 1}))
        buys = _rows(result_df, "buy")
        assert len(buys) == 1
        assert buys["price"].iloc[0] == pytest.approx(1050.0)

    def test_metrics_exclude_fill_day(self):
        """約定の日の出来高が少なくても、前の日までが十分なら成行のまま（先読みしない）"""
        df = _df(
            [(1050.0, 1060.0, 1040.0, 1050.0), (1050.0, 1050.0, 1050.0, 1050.0)],
            _HIGH_VOLUME,
            False,
        )
        df.loc[df.index[5], "Volume"] = 1.0
        result_df, _ = _bt().simulate_trading(df, _signal(df, {4: 1}))
        buys = _rows(result_df, "buy")
        assert len(buys) == 1
        assert buys["price"].iloc[0] == pytest.approx(1050.0)
