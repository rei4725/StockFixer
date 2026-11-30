"""StockFixer の DB から研究用の写しを抜く（読むだけ）。

stock_features の各行の *_lag1 は「その行の日付の1つ前の取引日」の足である。
そこから銘柄ごとの日足（OHLCV）を組み立て直し、data/bars.parquet に置く。
ルールの合図の成績 rule_signal_outcomes も data/rule_outcomes.parquet に写す。

使い方: py -m sfr.extract
"""

from __future__ import annotations

import io
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CONTAINER, USER, DB = "stockfixer-postgres", "sf_reader", "stockfixer"


def copy_csv(select: str) -> pd.DataFrame:
    stdin = (
        "BEGIN TRANSACTION READ ONLY;\n"
        "SET LOCAL statement_timeout = '600s';\n"
        f"COPY ({select}) TO STDOUT WITH CSV HEADER;\n"
        "ROLLBACK;\n"
    )
    cmd = [
        "docker",
        "exec",
        "-i",
        CONTAINER,
        "psql",
        "-q",
        "-U",
        USER,
        "-d",
        DB,
        "-v",
        "ON_ERROR_STOP=1",
    ]
    proc = subprocess.run(cmd, input=stdin.encode(), capture_output=True, timeout=900)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode(errors="replace")[:500])
    return pd.read_csv(io.BytesIO(proc.stdout), dtype={"symbol": str}, low_memory=False)


def build_bars(raw: pd.DataFrame) -> pd.DataFrame:
    """行 d の *_lag1 を、同じ銘柄の1つ前の行の日付の足として並べ直す。"""
    raw = raw.sort_values(["market", "symbol", "date"]).reset_index(drop=True)
    raw["bar_date"] = raw.groupby(["market", "symbol"])["date"].shift(1)
    bars = raw.dropna(subset=["bar_date"]).rename(
        columns={
            "Open_lag1": "open",
            "High_lag1": "high",
            "Low_lag1": "low",
            "Close_lag1": "close",
            "Volume_lag1": "volume",
        }
    )
    bars = bars[["market", "symbol", "bar_date", "open", "high", "low", "close", "volume"]]
    bars = bars.rename(columns={"bar_date": "date"})
    # 最終行の日付の足（終値）は stock_features に無いので、足は最終行の1つ前の日までになる
    return bars.drop_duplicates(["market", "symbol", "date"]).reset_index(drop=True)


def main() -> None:
    DATA.mkdir(exist_ok=True)
    raw = copy_csv(
        'SELECT market, symbol, date, "Open_lag1", "High_lag1", "Low_lag1", "Close_lag1", '
        '"Volume_lag1", y FROM stock_features'
    )
    raw["date"] = pd.to_datetime(raw["date"])
    raw.to_parquet(DATA / "features_raw.parquet", index=False)
    bars = build_bars(raw)
    bars.to_parquet(DATA / "bars.parquet", index=False)
    print(
        f"bars: {len(bars)} rows, {bars['symbol'].nunique()} symbols, "
        f"{bars['date'].min()}..{bars['date'].max()}"
    )

    rules = copy_csv("SELECT * FROM rule_signal_outcomes")
    rules.to_parquet(DATA / "rule_outcomes.parquet", index=False)
    print(f"rule_outcomes: {len(rules)} rows")


if __name__ == "__main__":
    main()
