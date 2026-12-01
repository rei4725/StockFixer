"""
モデル昇格ゲートの I/O の無い判定の部品（#2414）

promotion_gate.py の evaluate_promotion が使う、DB やファイルを読まない手伝いを置く。
promotion_gate.py は同じ名前で import し直すので、今までの import はそのまま通る。
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

# Hit Rate: shadow の方向正解率が _HIT_RATE_FLOOR 以上
_HIT_RATE_FLOOR = 0.50


def _wf_mean(df: pd.DataFrame, model_name: str, col: str) -> Optional[float]:
    """Walk-Forward サマリーから指定モデルの指定列の平均値を返す。

    model_name 列が存在しない場合は全行を対象とする（単一モデルのレポート）。
    """
    work = df.copy()
    if "model_name" in work.columns:
        mask = work["model_name"] == model_name
        work = work[mask]
    if work.empty or col not in work.columns:
        return None
    val = pd.to_numeric(work[col], errors="coerce").mean()
    return float(val) if not pd.isna(val) else None


def _hit_rate_criterion(
    shadow_hit_rate: Optional[float],
    current_hit_rate: Optional[float],
    baseline_shadow: dict,
    baseline_current: dict,
    wf_not_comparable: bool,
) -> dict:
    """基準4の criteria を返す（#1985）。

    的中率は上がる割合で動くので、絶対の線ではなく「常に多い方を言った場合の的中率との差」
    （hit_rate_minus_majority）が同じ窓の current 以上かで判定する。両モデルの日ごとの順位相関
    （daily_rank_corr）も並べる（判定には使わない。影の比べの勝ちの条件で見ている）。
    どちらかの差を測れないとき（予想と実際の変化率の列が無いなど）は、前の判定
    （的中率 >= 0.50、WF を比べられないときは current 以上も）に戻す。
    """
    shadow_edge = baseline_shadow.get("hit_rate_minus_majority")
    current_edge = baseline_current.get("hit_rate_minus_majority")
    criterion: dict = {"shadow": shadow_hit_rate}
    if shadow_hit_rate is None:
        passed = False
    elif shadow_edge is not None and current_edge is not None:
        criterion["rule"] = "hit_rate_minus_majority"
        criterion["threshold"] = current_edge
        passed = shadow_edge >= current_edge
    else:
        criterion["rule"] = "floor"
        criterion["floor"] = _HIT_RATE_FLOOR
        passed = shadow_hit_rate >= _HIT_RATE_FLOOR
        if wf_not_comparable:
            passed = passed and current_hit_rate is not None and shadow_hit_rate >= current_hit_rate
    criterion.update(
        {
            "shadow_minus_majority": shadow_edge,
            "current_minus_majority": current_edge,
            "shadow_daily_rank_corr": baseline_shadow.get("daily_rank_corr"),
            "current_daily_rank_corr": baseline_current.get("daily_rank_corr"),
            "passed": passed,
        }
    )
    if wf_not_comparable:
        criterion["current"] = current_hit_rate
    return criterion
