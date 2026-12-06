"""乗り換えの道（sfr/rotation.py）の日足を yfinance から取る（読むだけ。外部データとして信用しない）。
出力: data/ext/yf_long/rotation.parquet（symbol, date, close。auto_adjust=True なので投信は分配込み）

投信は分配込みの値段で、配当込みの指数の代わりに使う。^NDX は値段だけ（配当の分、不利）。
"""

import pandas as pd
import yfinance as yf
from sfr.harness import DATA

OUT = DATA / "ext" / "yf_long"
SYMBOLS = [
    "VFINX",
    "NAESX",
    "VWUSX",
    "^NDX",
    "PRNHX",
    "FSPTX",
    "FSPHX",
    "FSENX",
    "FSUTX",
    "FSRBX",
    "VGPMX",
    "FSELX",
    "VUSTX",
    "VBMFX",
    "^IRX",
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = yf.download(SYMBOLS, period="max", auto_adjust=True, progress=False, threads=True)["Close"]
    d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
    long = d.stack(future_stack=True).dropna().rename("close").reset_index()
    long.columns = ["date", "symbol", "close"]
    long.to_parquet(OUT / "rotation.parquet")
    print(long.groupby("symbol").date.agg(["min", "max", "count"]))


if __name__ == "__main__":
    main()
