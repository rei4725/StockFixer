"""YFinance 市場データアダプター

MarketDataPort ポートの yfinance 実装。
既存の YFinanceDataSource に委譲する。
"""

import pandas as pd

import src.market_data.yf_client as yf_client
from src.domain.ports import MarketDataPort
from src.market_data.yfinance_source import YFinanceDataSource
from src.utils.logger import get_logger

logger = get_logger(__name__)


class YFinanceMarketDataAdapter(MarketDataPort):
    """yfinance を使った市場データ取得アダプター"""

    def __init__(self) -> None:
        self._source = YFinanceDataSource()

    def get_stock_data(
        self,
        symbol: str,
        market: str,
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        return self._source.get_stock_data(symbol, market, start_date, end_date)

    def get_forex_data(
        self,
        pair: str,
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        return self._source.get_forex_data(pair, start_date, end_date)

    def get_ohlcv(self, symbol: str, period: str, auto_adjust: bool = True) -> pd.DataFrame:
        return yf_client.download(symbol, period=period, interval="1d", auto_adjust=auto_adjust)

    def get_latest_price(self, symbol: str) -> float:
        df = yf_client.download(symbol, period="1d", interval="1d")
        if df.empty or "Close" not in df.columns:
            return 0.0
        return float(df["Close"].iloc[-1])

    def get_splits(self, symbol: str) -> pd.Series | None:
        """分割の記録を返す。記録が分からないとき（取得の例外、分割も値動きも空）は None

        yfinance は一時の失敗で例外を出さずに空を返すことがあるので、分割が空のときは
        値動きも見て、値動きも空なら「分割なし」と見分けられないとして None を返す（#2716）。
        """
        import yfinance as yf

        try:
            source = yf.Ticker(symbol)
            splits = source.splits
            if not isinstance(splits, pd.Series):
                return None
            if splits.empty:
                history = source.history(period="max", actions=True)
                if history is None or history.empty:
                    logger.warning("%s: 株式分割の記録も値動きも空のため記録が分からない", symbol)
                    return None
        except Exception:
            logger.warning("%s: 株式分割の記録を取れない", symbol, exc_info=True)
            return None
        return splits

    def get_ohlcv_with_indicators(self, ticker: str, lookback_days: int) -> pd.DataFrame | None:
        """OHLCV を取得しテクニカル指標を付与して返す。データなし時は None。

        最後の足より前の、四本値の欠けた足は指標の前に落とす（#3055）。前の日の欠けで
        ルールのシグナルが黙って HOLD になるのを防ぐ。最後の足は欠けていても残し、
        呼び手がその日を「終値の欠け」として出さないようにする（前の日の足で代えない）。
        """
        from src.market_data.bar_close import drop_nan_ohlc_bars
        from src.market_data.technical import add_technical_indicators

        df = yf_client.download(ticker, period=f"{lookback_days}d")
        if df is None or df.empty:
            return None
        earlier = drop_nan_ohlc_bars(df.iloc[:-1], "rule_signal", ticker)
        if earlier is not None and len(earlier) < len(df) - 1:
            df = pd.concat([earlier, df.iloc[-1:]])
        return add_technical_indicators(df)
