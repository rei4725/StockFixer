"""yfinance の get_earnings_dates で JP 250 銘柄の決算日と EPS サプライズを取る（読むだけ）。
出力: data/ext/yf_earnings/earnings.parquet（外部データ。信用しない）
"""

import time

import pandas as pd
import yfinance as yf
from sfr.harness import DATA, load_bars

OUT = DATA / "ext" / "yf_earnings" / "earnings.parquet"


def main():
    syms = sorted(load_bars().query("market=='jp'").symbol.unique())
    rows, fail = [], []
    for i, s in enumerate(syms):
        try:
            d = yf.Ticker(f"{s}.T").get_earnings_dates(limit=40)
        except Exception as e:
            d = None
            fail.append((s, repr(e)[:80]))
        if d is not None and len(d):
            d = d.reset_index().rename(
                columns={
                    "Earnings Date": "ts",
                    "EPS Estimate": "eps_est",
                    "Reported EPS": "eps_rep",
                    "Surprise(%)": "surprise_pct",
                }
            )
            d["ts_utc"] = pd.to_datetime(d["ts"], utc=True)
            d["symbol"] = s
            rows.append(d[["symbol", "ts_utc", "eps_est", "eps_rep", "surprise_pct"]])
        else:
            fail.append((s, "empty"))
        time.sleep(0.4)
        if i % 50 == 0:
            print(i, s, flush=True)
    df = pd.concat(rows, ignore_index=True)
    df.to_parquet(OUT)
    print("rows", len(df), "symbols", df.symbol.nunique(), "fail", len(fail), fail[:20])


if __name__ == "__main__":
    main()
