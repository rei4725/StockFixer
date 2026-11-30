"""ルールの採点の backtest_gap（選んだときのバックテストの勝率と、錨の5日の的中率の並べ）。

rule_report.py から分けた（#2304）。今の欄（backtest_gap・backtest_gap_combined）の値と当て方は
変えず、当て推量の行の数・どちらにも入らず消えた行の数・シグナルの日以前の rule_best_history で
当たった行だけの strict の値を、別の鍵（backtest_gap_strict・backtest_gap_combined_strict）に並べる。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.scoring.anchor import ANCHOR_HORIZON
from src.scoring.predicted_at import day_key as _day

_DIRECTIONS: tuple[tuple[str, int], ...] = (("buy", 1), ("sell", -1))


def _num(v: Any) -> float | None:
    return None if v is None or pd.isna(v) else float(v)


def _sell_only(df: pd.DataFrame) -> pd.Series:
    """売りだけの印（#1889）。列の無い古い行と値の無い行は印なし（選ばれたルール）と読む。"""
    if "sell_only" not in df.columns:
        return pd.Series(False, index=df.index)
    return df["sell_only"].eq(True)


def _gap_assign(
    h5: pd.DataFrame, best_history: pd.DataFrame, best_now: pd.DataFrame
) -> pd.DataFrame:
    """5日のシグナルに評価を当てる。

    シグナルの日以前で一番新しい rule_best_history の評価を当てる。その銘柄に評価が
    まだ無いシグナルは今の rule_best_by_symbol を当て、approx を立てる。
    """
    left = h5.assign(day=_day(h5["date"])).sort_values("day")
    if best_history.empty:
        m = left.assign(evaluated_on=pd.NaT, best_rule=None, win_rate=np.nan, sell_only=False)
    else:
        hist = best_history[["evaluated_on", "symbol", "best_rule", "win_rate"]].copy()
        hist["sell_only"] = _sell_only(best_history)
        hist["evaluated_on"] = _day(hist["evaluated_on"])
        hist["symbol"] = hist["symbol"].astype(str)
        m = pd.merge_asof(
            left,
            hist.sort_values("evaluated_on"),
            left_on="day",
            right_on="evaluated_on",
            by="symbol",
            direction="backward",
        )
    approx = m["evaluated_on"].isna()
    if not best_now.empty:
        now = best_now[["symbol", "best_rule", "win_rate"]].copy()
        now["sell_only"] = _sell_only(best_now)
        now["symbol"] = now["symbol"].astype(str)
        fb = m[["symbol"]].merge(now, on="symbol", how="left").set_index(m.index)
        m.loc[approx, "best_rule"] = fb.loc[approx, "best_rule"]
        m.loc[approx, "win_rate"] = fb.loc[approx, "win_rate"]
        m.loc[approx, "sell_only"] = fb.loc[approx, "sell_only"]
    return m.assign(approx=approx)


def _gap_split(
    m: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(評価のルールが合う行, 合わない行, 売りだけの行, 評価の無い行) に分ける。

    当てた評価が売りだけ（その週に選ばれたルールでない）のシグナルは、合う行にも合わない行にも
    入れない。評価の無い行は、best_rule が無い行と、best_rule は合うが勝率の無い行である。
    """
    sell_only = _sell_only(m)
    rest = m[~sell_only]
    has_rule = rest["best_rule"].notna()
    unmatched = rest[has_rule & (rest["best_rule"] != rest["key"])]
    same = rest["best_rule"] == rest["key"]
    matched = rest[same & rest["win_rate"].notna()]
    no_eval = rest[~has_rule | (same & rest["win_rate"].isna())]
    return matched, unmatched, m[sell_only], no_eval


def _gap_matches(
    h5: pd.DataFrame, best_history: pd.DataFrame, best_now: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """5日のシグナルに評価を当て、(評価のルールが合う行, 合わない行, 売りだけの行) を返す。"""
    matched, unmatched, sell_only, _no_eval = _gap_split(_gap_assign(h5, best_history, best_now))
    return matched, unmatched, sell_only


def _gap_entry(sub: pd.DataFrame, n_unmatched: int, n_sell_only: int) -> dict[str, Any]:
    n = int(len(sub))
    return {
        "backtest_win_rate": _num(sub["win_rate"].astype(float).mean()) if n else None,
        "live_hit_rate_h5": float(sub["hit"].astype(float).mean()) if n else None,
        "n_h5": n,
        "n_unmatched": int(n_unmatched),
        "n_sell_only": int(n_sell_only),
        "approx": bool(sub["approx"].any()) if n else True,
    }


def _baseline(sub: pd.DataFrame) -> float | None:
    return _num(pd.to_numeric(sub["baseline"], errors="coerce").mean()) if len(sub) else None


def _gap_side(sub: pd.DataFrame, n_unmatched: int, n_sell_only: int, side: str) -> dict[str, Any]:
    """1つの向きの並べ。往復の勝率は買いの取引だけなので、売りの側は null にする。"""
    out = _gap_entry(sub, n_unmatched, n_sell_only)
    if side != "buy":
        out["backtest_win_rate"] = None
    base = _baseline(sub)
    hit = out["live_hit_rate_h5"]
    out["baseline_rate"] = base
    out["edge"] = None if base is None or hit is None else hit - base
    return out


def _strict_entry(sub: pd.DataFrame, n_no_eval: int) -> dict[str, Any]:
    """合う行のうち、当て推量の数と、シグナルの日以前の履歴で当たった行だけの値。"""
    strict = sub[~sub["approx"].astype(bool)]
    n = int(len(strict))
    return {
        "n_approx": int(len(sub)) - n,
        "n_no_eval": int(n_no_eval),
        "n_h5_strict": n,
        "live_hit_rate_h5_strict": float(strict["hit"].astype(float).mean()) if n else None,
        "backtest_win_rate_strict": (_num(strict["win_rate"].astype(float).mean()) if n else None),
    }


def _strict_side(sub: pd.DataFrame, n_no_eval: int, side: str) -> dict[str, Any]:
    out = _strict_entry(sub, n_no_eval)
    if side != "buy":
        out["backtest_win_rate_strict"] = None
    base = _baseline(sub[~sub["approx"].astype(bool)])
    hit = out["live_hit_rate_h5_strict"]
    out["baseline_rate_strict"] = base
    out["edge_strict"] = None if base is None or hit is None else hit - base
    return out


def backtest_gap_report(
    rule_scored: pd.DataFrame, best_history: pd.DataFrame, best_now: pd.DataFrame
) -> dict[str, dict[str, Any]]:
    """rule_accuracy の JSON の backtest_gap の4つの鍵を返す。

    backtest_gap（向きごと）・backtest_gap_combined（向きをまとめた）は今までどおり。
    backtest_gap_strict・backtest_gap_combined_strict は同じ形のルール（と向き）の鍵に、
    n_approx（合う行のうち当て推量の行）・n_no_eval（評価が無く、どちらにも入らず消えた行）・
    n_h5_strict・live_hit_rate_h5_strict・backtest_win_rate_strict（履歴で当たった行だけ）を並べ、
    向きごとの側には baseline_rate_strict・edge_strict も足す。
    """
    keys = ("backtest_gap", "backtest_gap_combined", "backtest_gap_strict")
    out: dict[str, dict[str, Any]] = {k: {} for k in keys + ("backtest_gap_combined_strict",)}
    h5 = rule_scored[rule_scored["horizon"] == ANCHOR_HORIZON]
    if h5.empty:
        return out
    matched, unmatched, sell_only, no_eval = _gap_split(_gap_assign(h5, best_history, best_now))
    n_un = unmatched["key"].value_counts()
    n_un_side = unmatched.groupby(["key", "direction"]).size()
    n_so = sell_only["key"].value_counts()
    n_so_side = sell_only.groupby(["key", "direction"]).size()
    n_ne = no_eval["key"].value_counts()
    n_ne_side = no_eval.groupby(["key", "direction"]).size()
    for r in sorted(h5["key"].unique()):
        sub = matched[matched["key"] == r]
        out["backtest_gap_combined"][r] = _gap_entry(sub, int(n_un.get(r, 0)), int(n_so.get(r, 0)))
        out["backtest_gap_combined_strict"][r] = _strict_entry(sub, int(n_ne.get(r, 0)))
        side_sub = {name: sub[sub["direction"] == d] for name, d in _DIRECTIONS}
        out["backtest_gap"][r] = {
            name: _gap_side(
                side_sub[name],
                int(n_un_side.get((r, d), 0)),
                int(n_so_side.get((r, d), 0)),
                name,
            )
            for name, d in _DIRECTIONS
        }
        out["backtest_gap_strict"][r] = {
            name: _strict_side(side_sub[name], int(n_ne_side.get((r, d), 0)), name)
            for name, d in _DIRECTIONS
        }
    return out


def _backtest_gap(
    rule_scored: pd.DataFrame, best_history: pd.DataFrame, best_now: pd.DataFrame
) -> tuple[dict[str, Any], dict[str, Any]]:
    """ルールごとに、選んだときのバックテストの勝率と、錨の5日の的中率を並べる。

    (向きごとの並べ, 向きをまとめた並べ) を返す。向きごとの並べは buy・sell の鍵を持ち、
    同じ向きの baseline_rate と edge を足す。backtest_win_rate は買いの往復の勝率なので
    buy の側だけに並べる。向きをまとめた並べは前の backtest_gap と同じ中身である。
    評価のルールがシグナルのルールと違う行は、勝率が無いので数えない（その数を
    n_unmatched に出す）。当てた評価が売りだけの行は、選ばれたルールの勝率でないので
    数えない（その数を n_sell_only に出す。#1889）。
    """
    out = backtest_gap_report(rule_scored, best_history, best_now)
    return out["backtest_gap"], out["backtest_gap_combined"]
