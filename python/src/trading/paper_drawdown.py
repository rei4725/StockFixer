"""紙の週の成績の、始まりからの最大の落ち込みと Calmar（#2209）。

週の道は、市場ごとに、評価額のある最初の日から週の終わりまでの日次の評価額と、
同じ期間のベンチマークの終値から、次の欄を足す（今の欄は変えない）。

- max_drawdown: 評価額の最大の落ち込み（率、0 以上）。各日の値 ÷ その日までの最高値 − 1 の
  最も低い値の符号を変えたもの。落ち込みの無い期間は 0.0
- annualized_return: 年率にした騰落率。評価額のある日数を n とすると、
  (最後の値 ÷ 最初の値) ** (252 ÷ (n − 1)) − 1（252 を1年の営業日の数とする）
- calmar: annualized_return ÷ max_drawdown
- benchmark_max_drawdown・benchmark_annualized_return・benchmark_calmar: ベンチマークの買い持ちの同じ値

評価額が1日しか無いときは、落ち込みを 0.0、年率と Calmar を null にする。日々の騰落の数
（n − 1）が MIN_CALMAR_DAYS より少ないときと、落ち込みが 0 のときも Calmar は null にする
（短い期間の年率は大きく振れ、0 で割れないため）。
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import pandas as pd
import yfinance as yf

from src.utils.logger import get_logger

logger = get_logger(__name__)

TRADING_DAYS_PER_YEAR = 252
# Calmar を書く、日々の騰落の数の下限（約1か月）
MIN_CALMAR_DAYS = 20

# (ticker, start, end) -> 日次の終値 Series（end の日は含めない）。取れなければ None
BenchmarkCloseLoader = Callable[[str, str, str], Optional[pd.Series]]


def max_drawdown(values: pd.Series) -> Optional[float]:
    """最大の落ち込み（率、0 以上）を返す。値が無いか 0 以下の値があれば None。"""
    series = values.dropna()
    if series.empty or (series <= 0).any():
        return None
    drawdown = series / series.cummax() - 1
    return float(-drawdown.min()) if drawdown.min() < 0 else 0.0


def annualized_return(values: pd.Series) -> Optional[float]:
    """(最後 ÷ 最初) ** (252 ÷ (n − 1)) − 1 を返す。値が2つ未満か 0 以下なら None。"""
    series = values.dropna()
    if len(series) < 2 or (series <= 0).any():
        return None
    total = float(series.iloc[-1]) / float(series.iloc[0])
    return total ** (TRADING_DAYS_PER_YEAR / (len(series) - 1)) - 1


def calmar(values: pd.Series) -> Optional[float]:
    """年率 ÷ 最大の落ち込みを返す。日々の騰落が MIN_CALMAR_DAYS 未満か落ち込みが 0 なら None。"""
    series = values.dropna()
    if len(series) - 1 < MIN_CALMAR_DAYS:
        return None
    drawdown = max_drawdown(series)
    annual = annualized_return(series)
    if drawdown is None or annual is None or drawdown == 0:
        return None
    return annual / drawdown


def _rounded(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(value, 6)


def drawdown_fields(equity: Optional[pd.Series], benchmark: Optional[pd.Series]) -> dict[str, Any]:
    """週のファイルの市場の欄に足す値を返す。取れない値は None。"""
    fields: dict[str, Any] = {}
    for prefix, series in (("", equity), ("benchmark_", benchmark)):
        values = pd.Series(dtype=float) if series is None else series
        fields[f"{prefix}max_drawdown"] = _rounded(max_drawdown(values))
        fields[f"{prefix}annualized_return"] = _rounded(annualized_return(values))
        fields[f"{prefix}calmar"] = _rounded(calmar(values))
    return fields


def default_benchmark_close_loader(ticker: str, start: str, end: str) -> Optional[pd.Series]:
    """yfinance からベンチマークの日次の終値を返す。取れなければ None（週の道は止めない）。"""
    try:
        df = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=True)
    except Exception:
        logger.warning("ベンチマークの終値の取得失敗のため null にする: %s", ticker, exc_info=True)
        return None
    if df is None or df.empty or "Close" not in df.columns:
        logger.warning("ベンチマークの終値が空のため null にする: %s", ticker)
        return None
    close = df["Close"].copy()
    idx = pd.to_datetime(close.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    close.index = idx.normalize()
    return close


def benchmark_closes(
    loader: Optional[BenchmarkCloseLoader],
    ticker: str,
    index: pd.DatetimeIndex,
) -> Optional[pd.Series]:
    """評価額と同じ日の並び（index）にそろえたベンチマークの終値を返す。

    休場の日は前の終値で埋める。最初の日より前の終値が無い頭の日は落とす。
    """
    if loader is None or index.empty:
        return None
    start = (index[0] - pd.offsets.BDay(10)).date().isoformat()
    end = (index[-1] + pd.Timedelta(days=1)).date().isoformat()
    try:
        closes = loader(ticker, start, end)
    except Exception:
        logger.warning("ベンチマークの終値の取得失敗のため null にする: %s", ticker, exc_info=True)
        return None
    if closes is None or closes.empty:
        return None
    closes = closes.sort_index()
    aligned = closes.reindex(closes.index.union(index)).ffill().reindex(index)
    return aligned.dropna()
