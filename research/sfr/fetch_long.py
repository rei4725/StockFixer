"""yfinance から長い期間の日足を取る（読むだけ。外部データとして信用しない）。
出力: data/ext/yf_long/
  index.parquet     指数と金利（^N225 1965-, ^GSPC 1927-, ^NDX 1985-, ^IRX 1960-,
                    ^SP500TR 1988- 配当込み, SPY 1993- 配当込みに調整, ^FTSE 1984-,
                    ^GDAXI 1987- 配当込み, 1306.T 2009- 分割の調整漏れあり・使わない）
  jp_stocks.parquet 今の JP 250 銘柄の、取れるだけの日足（多くは 2000 年ごろから）

注意: yfinance には今も上場している銘柄しか無い。個別株の長い試しは生き残りの偏りで良く見える。
指数（^N225・^GSPC・^FTSE など）は値段だけの指数で、配当は入っていない。
--index-only を付けると指数だけを取る（本番の DB の写しが要らない）。
"""

import sys

import pandas as pd
import yfinance as yf
from sfr.harness import DATA, load_bars

OUT = DATA / "ext" / "yf_long"
INDEX = ["^N225", "^GSPC", "^NDX", "^IRX", "^SP500TR", "SPY", "^FTSE", "^GDAXI", "1306.T"]


def _long(df: pd.DataFrame) -> pd.DataFrame:
    df = df.stack(level=1, future_stack=True).reset_index()
    df.columns = [c.lower() for c in df.columns]
    df = df.rename(columns={"ticker": "symbol"})
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    return df.dropna(subset=["close"])[["symbol", "date", "open", "high", "low", "close", "volume"]]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    idx = _long(yf.download(INDEX, period="max", auto_adjust=True, progress=False, threads=True))
    idx.to_parquet(OUT / "index.parquet")
    print(idx.groupby("symbol").date.agg(["min", "max", "count"]))
    if "--index-only" in sys.argv[1:]:
        return

    syms = sorted(load_bars().query("market=='jp'").symbol.unique())
    st = _long(
        yf.download(
            [f"{s}.T" for s in syms], period="max", auto_adjust=True, progress=False, threads=True
        )
    )
    st["symbol"] = st.symbol.str.removesuffix(".T")
    st.to_parquet(OUT / "jp_stocks.parquet")
    first = st.groupby("symbol").date.min()
    print(
        "jp stocks",
        st.symbol.nunique(),
        "/",
        len(syms),
        {y: int((first.dt.year <= y).sum()) for y in (2000, 2005, 2010, 2015)},
    )


if __name__ == "__main__":
    main()
