"""backtest_gap の当て推量の数・消えた数・履歴の行だけの strict の欄のテスト（#2304）。"""

from __future__ import annotations

from datetime import date

import pandas as pd

from src.scoring.rule_report import backtest_gap_report


def _scored(rows: list[tuple[date, str, str, int, bool]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": [r[0] for r in rows],
            "symbol": [r[1] for r in rows],
            "key": [r[2] for r in rows],
            "direction": [r[3] for r in rows],
            "horizon": [5] * len(rows),
            "hit": [r[4] for r in rows],
            "baseline": [0.5] * len(rows),
            "signed_return": [0.01] * len(rows),
        }
    )


def _hist(rows: list[tuple[date, str, str, float]]) -> pd.DataFrame:
    cols = ["evaluated_on", "market", "symbol", "best_rule", "win_rate", "num_trades"]
    return pd.DataFrame([(d, "jp", s, r, w, 10) for d, s, r, w in rows], columns=cols)


def _now(rows: list[tuple[str, str, float | None]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "market": ["jp"] * len(rows),
            "symbol": [r[0] for r in rows],
            "best_rule": [r[1] for r in rows],
            "win_rate": [r[2] for r in rows],
            "num_trades": [10] * len(rows),
        }
    )


def _approx_case() -> dict:
    # A の brk の買い: 10-01・10-05 は履歴が無く今の評価（0.6）で当たり、どちらも外れ。
    # 10-12 は 10-10 の履歴（0.8）で当たり、当たり
    scored = _scored(
        [
            (date(2026, 10, 1), "A", "brk", 1, False),
            (date(2026, 10, 5), "A", "brk", 1, False),
            (date(2026, 10, 12), "A", "brk", 1, True),
        ]
    )
    hist = _hist([(date(2026, 10, 10), "A", "brk", 0.8)])
    return backtest_gap_report(scored, hist, _now([("A", "brk", 0.6)]))


def test_strict_uses_history_rows_only() -> None:
    out = _approx_case()
    buy = out["backtest_gap_strict"]["brk"]["buy"]
    assert buy["n_approx"] == 2
    assert buy["n_h5_strict"] == 1
    assert buy["live_hit_rate_h5_strict"] == 1.0
    assert abs(buy["backtest_win_rate_strict"] - 0.8) < 1e-9
    assert abs(buy["baseline_rate_strict"] - 0.5) < 1e-9
    assert abs(buy["edge_strict"] - 0.5) < 1e-9
    assert buy["n_no_eval"] == 0
    sell = out["backtest_gap_strict"]["brk"]["sell"]
    assert sell["n_approx"] == 0 and sell["n_h5_strict"] == 0
    assert sell["live_hit_rate_h5_strict"] is None
    assert sell["backtest_win_rate_strict"] is None
    assert sell["edge_strict"] is None
    comb = out["backtest_gap_combined_strict"]["brk"]
    assert comb["n_approx"] == 2
    assert comb["n_h5_strict"] == 1
    assert comb["live_hit_rate_h5_strict"] == 1.0
    assert abs(comb["backtest_win_rate_strict"] - 0.8) < 1e-9


def test_current_values_unchanged() -> None:
    out = _approx_case()
    buy = out["backtest_gap"]["brk"]["buy"]
    # 今の欄は当て推量の行を含めたまま
    assert buy["n_h5"] == 3
    assert abs(buy["live_hit_rate_h5"] - 1 / 3) < 1e-9
    assert abs(buy["backtest_win_rate"] - (0.6 + 0.6 + 0.8) / 3) < 1e-9
    assert buy["approx"] is True
    assert buy["n_unmatched"] == 0
    assert "n_approx" not in buy
    assert out["backtest_gap_combined"]["brk"]["n_h5"] == 3


def test_no_eval_counts_rows_without_best_rule() -> None:
    # B は評価がどこにも無い。C は今の評価が brk でも勝率が無い。A は今の評価が別のルール
    scored = _scored(
        [
            (date(2026, 10, 1), "A", "brk", 1, True),
            (date(2026, 10, 1), "B", "brk", 1, True),
            (date(2026, 10, 2), "B", "brk", -1, False),
            (date(2026, 10, 1), "C", "brk", 1, True),
        ]
    )
    now = _now([("A", "rsi", 0.7), ("C", "brk", None)])
    # 本番と同じく履歴はある（A・B・C には無い）。履歴が空で今の評価に無い銘柄があると、
    # 売りだけの印の bool の列に NaN を入れて落ちる（直す前からの形。この Issue では変えない）
    hist = _hist([(date(2026, 9, 1), "Z", "brk", 0.5)])
    out = backtest_gap_report(scored, hist, now)
    buy = out["backtest_gap_strict"]["brk"]["buy"]
    assert buy["n_no_eval"] == 2
    assert out["backtest_gap_strict"]["brk"]["sell"]["n_no_eval"] == 1
    assert out["backtest_gap_combined_strict"]["brk"]["n_no_eval"] == 3
    # 別のルールの行は今までどおり n_unmatched で、消えた数には入らない
    assert out["backtest_gap"]["brk"]["buy"]["n_unmatched"] == 1
    assert out["backtest_gap"]["brk"]["buy"]["n_h5"] == 0
    assert buy["n_approx"] == 0


def test_empty_scored() -> None:
    out = backtest_gap_report(_scored([]), pd.DataFrame(), pd.DataFrame())
    assert out == {
        "backtest_gap": {},
        "backtest_gap_combined": {},
        "backtest_gap_strict": {},
        "backtest_gap_combined_strict": {},
    }
