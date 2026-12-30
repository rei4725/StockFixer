"""週の Walk-Forward の wf_summary_*.csv から、銘柄ごとと回ごとの勝ち負けの表を作る（#2292）。

walk_forward_trend は回と市場ごとの平均と中央値だけを出し、銘柄を回をまたいで並べる道が無かった。
ここでは読むだけで、次の2つの表を作る。本番のジョブ・昇格の判定には組み込まない。

1. 銘柄ごと（market, symbol）の表
   - losing_streak: その銘柄が載った回を新しい順にたどり、total_return が負の回が何回続いているか。
     正か 0 の回で切れる。error の回・total_return が欠けた回は、負とも正とも測れていないので、
     数えに足さずに飛ばし、古い回へ数えを持ち越す（#2828）
   - 銘柄が載っていない回（欠けた回）は飛ばし、その銘柄が載った回だけを並べる。
     last_run で、その銘柄が最後に載った回を見る
   - recent_total_return_mean / recent_sharpe_ratio_mean: その銘柄が載った直近 N 回の平均
     （error の回と欠けは除く）。recent_n_valid はそのうち平均に使えた回の数
   - n_errors: error の列に空でない値がある回の数
   - streak_n_versions / recent_n_versions: losing_streak に数えた回と、直近の平均に使えた回の、
     バックテストのコードの版の数（#3932。版の列の無い回は unrecorded を1つの版に数える）。
     2 以上なら、その数えと平均は版の境をまたいでいる。版で数えを切らず印だけにするので、
     losing_streak と直近の平均は今の数え方のまま
2. 回と市場（ALL と各 market）ごとの、total_return が正の銘柄の割合の表
   - 分母は error でなく total_return が数である銘柄。分母が 0 なら割合は欠け
"""

from typing import Any

import pandas as pd

from src.reporting.walk_forward_trend import (
    ALL_MARKETS,
    error_mask,
    format_walk_forward_trend_csv,
    format_walk_forward_trend_markdown,
    load_walk_forward_summaries,
    row_versions,
)

DEFAULT_RECENT_N = 4

SYMBOL_COLUMNS: tuple[str, ...] = (
    "market",
    "symbol",
    "n_runs",
    "n_errors",
    "first_run",
    "last_run",
    "losing_streak",
    "recent_n_valid",
    "recent_total_return_mean",
    "recent_sharpe_ratio_mean",
    "streak_n_versions",
    "recent_n_versions",
)
_LONG_COLUMNS = ["run", "market", "symbol", "total_return", "sharpe_ratio", "is_error", "version"]
POSITIVE_COLUMNS: tuple[str, ...] = (
    "run",
    "market",
    "n_symbols",
    "n_valid",
    "n_positive",
    "positive_rate",
)


def _numeric(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(float("nan"), index=df.index, dtype=float)
    return pd.to_numeric(df[column], errors="coerce")


def _long_table(runs: list[tuple[str, pd.DataFrame]]) -> pd.DataFrame:
    """全部の回を (run, market, symbol, total_return, sharpe_ratio, is_error) の1つの表にする。"""
    frames: list[pd.DataFrame] = []
    for run, df in runs:
        if "symbol" not in df.columns:
            continue
        frames.append(
            pd.DataFrame(
                {
                    "run": run,
                    "market": df["market"].astype(str),
                    "symbol": df["symbol"].astype(str),
                    "total_return": _numeric(df, "total_return"),
                    "sharpe_ratio": _numeric(df, "sharpe_ratio"),
                    "is_error": error_mask(df),
                    "version": row_versions(df),
                }
            )
        )
    if not frames:
        return pd.DataFrame(columns=_LONG_COLUMNS)
    return pd.concat(frames, ignore_index=True)


def _streak_positions(total_returns: list[float], errors: list[bool]) -> list[int]:
    """新しい順の値をたどり、負けの続きに数えた位置を返す（正・0 で切れる）。

    error の回と total_return が欠けた回は、負とも正とも測れていないので、
    数えに足さずに飛ばし、古い回へ数えを持ち越す（#2828）。
    """
    positions: list[int] = []
    for i, (value, is_error) in enumerate(zip(total_returns, errors)):
        if is_error or value != value:
            continue
        if value >= 0:
            break
        positions.append(i)
    return positions


def _losing_streak(total_returns: list[float], errors: list[bool]) -> int:
    """新しい順の値をたどり、負が続いた数を返す（正・0 で切れる。数え方は _streak_positions）。"""
    return len(_streak_positions(total_returns, errors))


def _symbol_row(market: str, symbol: str, group: pd.DataFrame, recent_n: int) -> dict[str, Any]:
    group = group.sort_values("run", kind="stable")
    newest_first = group.iloc[::-1]
    recent = newest_first.head(recent_n)
    valid = recent[~recent["is_error"].astype(bool)]
    streak = _streak_positions(
        [float(v) for v in newest_first["total_return"]],
        [bool(e) for e in newest_first["is_error"]],
    )
    versions = [str(v) for v in newest_first["version"]]
    return {
        "market": market,
        "symbol": symbol,
        "n_runs": int(len(group)),
        "n_errors": int(group["is_error"].astype(bool).sum()),
        "first_run": str(group["run"].iloc[0]),
        "last_run": str(group["run"].iloc[-1]),
        "losing_streak": len(streak),
        "recent_n_valid": int(valid["total_return"].notna().sum()),
        "recent_total_return_mean": float(valid["total_return"].mean()),
        "recent_sharpe_ratio_mean": float(valid["sharpe_ratio"].mean()),
        "streak_n_versions": len({versions[i] for i in streak}),
        "recent_n_versions": int(valid.loc[valid["total_return"].notna(), "version"].nunique()),
    }


def build_symbol_streaks(
    runs: list[tuple[str, pd.DataFrame]], recent_n: int = DEFAULT_RECENT_N
) -> pd.DataFrame:
    """銘柄ごとに負けの続いた回の数と直近 recent_n 回の平均の表を作る（市場・銘柄の順）。"""
    if recent_n < 1:
        raise ValueError(f"recent_n は 1 以上にする: {recent_n}")
    long = _long_table(runs)
    rows: list[dict[str, Any]] = []
    for (market, symbol), group in long.groupby(["market", "symbol"], sort=True):
        rows.append(_symbol_row(str(market), str(symbol), group, recent_n))
    return pd.DataFrame(rows, columns=list(SYMBOL_COLUMNS)).reset_index(drop=True)


def _positive_row(run: str, market: str, df: pd.DataFrame) -> dict[str, Any]:
    total_return = _numeric(df, "total_return")
    valid = total_return[~error_mask(df) & total_return.notna()]
    n_valid = int(len(valid))
    n_positive = int((valid > 0).sum())
    return {
        "run": run,
        "market": market,
        "n_symbols": int(len(df)),
        "n_valid": n_valid,
        "n_positive": n_positive,
        "positive_rate": float(n_positive / n_valid) if n_valid else float("nan"),
    }


def build_positive_share(runs: list[tuple[str, pd.DataFrame]]) -> pd.DataFrame:
    """回ごとに ALL と各市場の、total_return が正の銘柄の割合の表を作る。"""
    rows: list[dict[str, Any]] = []
    for run, df in runs:
        rows.append(_positive_row(run, ALL_MARKETS, df))
        markets = sorted(str(m) for m in df["market"].dropna().unique())
        for market in markets:
            rows.append(_positive_row(run, market, df[df["market"].astype(str) == market]))
    return pd.DataFrame(rows, columns=list(POSITIVE_COLUMNS)).reset_index(drop=True)


def load_symbol_streaks(report_dir: str, recent_n: int = DEFAULT_RECENT_N) -> pd.DataFrame:
    """report_dir の wf_summary_*.csv を読み、銘柄ごとの表を返す。"""
    return build_symbol_streaks(load_walk_forward_summaries(report_dir), recent_n)


def load_positive_share(report_dir: str) -> pd.DataFrame:
    """report_dir の wf_summary_*.csv を読み、回と市場ごとの正の割合の表を返す。"""
    return build_positive_share(load_walk_forward_summaries(report_dir))


def format_table_markdown(df: pd.DataFrame) -> str:
    """表を Markdown の表の文字列にする（欠けは null。行が無ければ「データなし」）。

    書き方は walk_forward_trend の市場ごとの表と同じものを使う（#2372）。
    """
    return format_walk_forward_trend_markdown(df)


def format_table_csv(df: pd.DataFrame) -> str:
    """表を CSV の文字列にする（欠けは null と書き、0 と分ける）。"""
    return format_walk_forward_trend_csv(df)
