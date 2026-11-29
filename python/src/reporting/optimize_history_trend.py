"""週の最適化の銘柄ごとの optimize_*.csv を全部読み、回ごとの最良の行の表を作る（#2290）。

書く側（backtest/optimizer/persistence.py の save_optimization_results）は回ごとに
results/optimize/<market>_<symbol>/optimize_<YYYYMMDD_HHMMSS>.csv を書くが、
optimal_params.json は銘柄の今の1行しか残さず、前の回に選ばれた閾値・SL/TP・成績を読み返す道が無かった。
ここでは読むだけで、銘柄と回（ファイル名の時刻）ごとに最良の行を1行にした表を作る。
本番のジョブには組み込まない。

- 読むのは <market>_<symbol>/optimize_YYYYMMDD_HHMMSS.csv だけで、銘柄の中は名前の時刻の順に並べる
- 読めないファイルは警告を出して飛ばす
- error の列に空でない値がある行を除き、残りから最良の行を選ぶ
- 並べ方は persistence.py の _sort_best_first と同じ（既定は sharpe_ratio、小さいほど良い指標は昇順）。
  reporting は backtest を import できない（.importlinter の BC independence）ため同じ規則をここに持ち、
  テストで _sort_best_first と結果が一致することを確かめる。sort_by の列が無ければファイルの順の先頭を選ぶ
- threshold_changed は銘柄ごとに、最良の行がある直前の回から閾値が変わったか。最初の回と、
  最良の行が無い回は欠け（null）にする
"""

import os
import re
from typing import Any, Optional

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)

_FILE_PATTERN = re.compile(r"^optimize_(\d{8}_\d{6})\.csv$")

# persistence.py の _LOWER_IS_BETTER と同じ集合（小さいほど良い指標）
_LOWER_IS_BETTER = frozenset({"cost_impact_return", "cost_impact_cash"})

DEFAULT_SORT_BY = "sharpe_ratio"
BEST_COLUMNS: tuple[str, ...] = (
    "threshold",
    "stop_loss_pct",
    "take_profit_pct",
    "sharpe_ratio",
    "total_return",
    "num_trades",
    "pbo",
)
COLUMNS: tuple[str, ...] = (
    ("market", "symbol", "run", "n_candidates", "n_errors") + BEST_COLUMNS + ("threshold_changed",)
)


def _split_symbol_dir(name: str) -> Optional[tuple[str, str]]:
    market, sep, symbol = name.partition("_")
    if not sep or not market or not symbol:
        return None
    return market, symbol


def load_optimize_runs(optimize_dir: str) -> list[tuple[str, str, str, pd.DataFrame]]:
    """optimize_dir の銘柄ごとの optimize_*.csv を読み、(market, symbol, 回, 表) の列を返す。"""
    try:
        dir_names = sorted(os.listdir(optimize_dir))
    except OSError as e:
        logger.warning("最適化の結果の置き場を読めない: %s (%s)", optimize_dir, e)
        return []
    runs: list[tuple[str, str, str, pd.DataFrame]] = []
    for dir_name in dir_names:
        symbol_dir = os.path.join(optimize_dir, dir_name)
        parsed = _split_symbol_dir(dir_name)
        if parsed is None or not os.path.isdir(symbol_dir):
            continue
        market, symbol = parsed
        try:
            names = os.listdir(symbol_dir)
        except OSError as e:
            logger.warning("銘柄の最適化の結果の置き場を読めない: %s (%s)", symbol_dir, e)
            continue
        matched = sorted((m.group(1), name) for name in names if (m := _FILE_PATTERN.match(name)))
        for run, name in matched:
            path = os.path.join(symbol_dir, name)
            try:
                df = pd.read_csv(path, encoding="utf-8-sig")
            except Exception as e:
                logger.warning("optimize の CSV を読めず飛ばす: %s (%s)", path, e)
                continue
            runs.append((market, symbol, run, df))
    return runs


def _error_mask(df: pd.DataFrame) -> pd.Series:
    if "error" not in df.columns:
        return pd.Series(False, index=df.index)
    errors = df["error"]
    return errors.notna() & (errors.astype(str).str.strip() != "")


def _best_row(valid: pd.DataFrame, sort_by: str) -> Optional[pd.Series]:
    if valid.empty:
        return None
    if sort_by in valid.columns:
        valid = valid.sort_values(sort_by, ascending=sort_by in _LOWER_IS_BETTER)
    return valid.iloc[0]


def _value(best: Optional[pd.Series], column: str) -> Any:
    if best is None or column not in best.index:
        return float("nan")
    value = best[column]
    return float("nan") if value is None or pd.isna(value) else value


def _changed(previous: Any, current: Any) -> bool:
    prev_missing = previous != previous
    cur_missing = current != current
    if prev_missing or cur_missing:
        return bool(prev_missing != cur_missing)
    return bool(previous != current)


def build_optimize_history_trend(
    runs: list[tuple[str, str, str, pd.DataFrame]],
    sort_by: str = DEFAULT_SORT_BY,
) -> pd.DataFrame:
    """銘柄と回ごとに最良の行を1行にし、直前の回から閾値が変わったかの列を足して返す。"""
    ordered = sorted(runs, key=lambda r: (r[0], r[1], r[2]))
    rows: list[dict[str, Any]] = []
    previous_threshold: dict[tuple[str, str], Any] = {}
    for market, symbol, run, df in ordered:
        errors = _error_mask(df)
        best = _best_row(df[~errors], sort_by)
        row: dict[str, Any] = {
            "market": market,
            "symbol": symbol,
            "run": run,
            "n_candidates": int(len(df)),
            "n_errors": int(errors.sum()),
        }
        for column in BEST_COLUMNS:
            row[column] = _value(best, column)
        key = (market, symbol)
        changed: Optional[bool] = None
        if best is not None:
            if key in previous_threshold:
                changed = _changed(previous_threshold[key], row["threshold"])
            previous_threshold[key] = row["threshold"]
        row["threshold_changed"] = changed
        rows.append(row)
    df_out = pd.DataFrame(rows, columns=list(COLUMNS)).reset_index(drop=True)
    df_out["threshold_changed"] = df_out["threshold_changed"].astype(object)
    return df_out


def load_optimize_history_trend(optimize_dir: str, sort_by: str = DEFAULT_SORT_BY) -> pd.DataFrame:
    """optimize_dir の optimize_*.csv を読み、銘柄と回ごとの最良の行の表を返す。"""
    return build_optimize_history_trend(load_optimize_runs(optimize_dir), sort_by=sort_by)


def _cell(value: Any) -> str:
    if value is None or value is pd.NA:
        return "null"
    if isinstance(value, float):
        return "null" if value != value else f"{value:.4g}"
    return str(value)


def format_optimize_history_trend_markdown(df: pd.DataFrame) -> str:
    """表を Markdown の表の文字列にする（欠けは null。行が無ければ「データなし」）。"""
    if df.empty:
        return "データなし"
    columns = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for values in df.itertuples(index=False):
        lines.append("| " + " | ".join(_cell(v) for v in values) + " |")
    return "\n".join(lines)


def format_optimize_history_trend_csv(df: pd.DataFrame) -> str:
    """表を CSV の文字列にする（欠けは null と書き、0 と分ける）。"""
    return df.to_csv(index=False, na_rep="null")
