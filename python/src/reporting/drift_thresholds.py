"""ドリフト判定（閾値超過銘柄の選び出し）の共通部品。

日次のドリフト検査（orchestration/jobs/drift_check.py）と月次レポートの
閾値超過銘柄数（reporting/kpi.py）が、同じ設定値・同じ式で数えるために使う（#1089）。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from src.utils.japan_time import isoformat_utc

# MAE の実効の線 = max(DRIFT_MAE_THRESHOLD, 全銘柄の MAE の中央値 × この倍率)
DRIFT_MAE_RELATIVE_RATIO_DEFAULT = "1.5"
# Hit Rate の実効の線 = min(DRIFT_HIT_RATE_THRESHOLD, 全銘柄の Hit Rate の中央値 - この幅)
# 20件の Hit Rate の標本のぶれ（p=0.45 で標準偏差 約0.11）の約2倍を幅にとる（#1045）
DRIFT_HIT_RATE_RELATIVE_MARGIN_DEFAULT = "0.20"
# 上の幅を決めた件数。これより少ない銘柄では、標本のぶれ（1/sqrt(n) に比例）に合わせて
# 幅を sqrt(この件数 / 件数) 倍に広げる（#3524）。最小サンプル数 10 件の銘柄に 0.20 を
# そのまま当てると、中央値 0.50 で偶然 3/10 以下になる割合が約17%で Warn の線を越えた。
# 広げた幅では中央値 0.50 のとき、偶然で当たる割合は 10件 約5.5%・11件 約3.3%・
# 13件 約4.6%・15件 約5.9%・18件 約4.8%・20件 約5.8%（二項分布、銘柄の独立を仮定）。
# この件数以上の銘柄の線は今までどおり 中央値 - 幅。
# MAE の判定は件数で線を変えず、最小サンプル数（min_samples）以上の銘柄に同じ線を当てる。
# MAE の線は中央値の 1.5 倍と下限 0.02 の大きい方で、件数の少なさは中央値の側にも出るため。
DRIFT_HIT_RATE_MARGIN_REFERENCE_SAMPLES = 20
# 日次のドリフト検査と週次学習の後の警告が判定に使う、銘柄ごとの直近の採点の件数（#3872）。
# 上の幅を決めた件数と同じ20件にし、学び直し済みの銘柄の古い外れを窓に長く残さない。
# 日次の精度の知らせと月報は既定の30件のまま（load_drift_summary の既定）。
# 週報は要注意の印と Claude 講評の要注意の行をこの件数の表で判定し、全体平均・市場ごとの
# 正解率と銘柄の表は既定の30件の表のまま（orchestration/jobs/weekly.py、#3878）
DRIFT_RECENT_N = DRIFT_HIT_RATE_MARGIN_REFERENCE_SAMPLES
# 評価した銘柄のうち閾値超えの割合がこの線以上の日を NF-303-3 の Warn と数える（#1369）。
# 10-26〜10-29 のふだんの日は 23〜47 / 約700 銘柄（3〜7%）、10-25 より前の傷んだ日は
# 約694 / 700 銘柄（99%）。ふだんの日の上の端の約2倍にとる
DRIFT_WARN_SHARE_DEFAULT = "0.15"
# 週報の前週比の改善・悪化の上位に並べる銘柄の、1週あたりの採点の件数の下限（#3607）。
# 週の採点は全5回（orchestration/jobs/weekly.py）なので、1銘柄の週の件数はたいてい5以下で、
# min_samples の10には届かない。5回の過半数の3件にとり、1〜2件の週（休場・採点の欠け）の
# ±50%〜±100% の差が上位の先頭に来るのを防ぐ
WEEKLY_DELTA_MIN_SAMPLES = 3
# 最後の予想がこの日数より古い銘柄は、もう予想していない銘柄として判定から外す（#1359）。
# 予想は毎営業日なので、月次（#1335）の30日では外れた銘柄が1か月近く枠を取り続ける。
# 年末年始・大型連休の休場（暦で最長6日ほど）と採点の1日の遅れで今の銘柄を外さず、
# 外れた銘柄は2週ほどで外れる長さとして10日にする。
# 日次のドリフト検査・週次学習の後の警告・運用監視ダッシュボードが同じ線で数える（#3028・#3356）
DRIFT_STALE_DAYS = 10


@dataclass(frozen=True)
class DriftThresholds:
    """ドリフト判定の設定値。既定値は環境変数・system_config が無いときの値と同じ。"""

    mae_threshold: float = 0.02
    hit_rate_threshold: float = 0.45
    min_samples: int = 10
    mae_relative_ratio: float = float(DRIFT_MAE_RELATIVE_RATIO_DEFAULT)
    hit_rate_relative_margin: float = float(DRIFT_HIT_RATE_RELATIVE_MARGIN_DEFAULT)
    warn_share: float = float(DRIFT_WARN_SHARE_DEFAULT)


@dataclass(frozen=True)
class DriftSelection:
    """判定の結果。triggered は閾値超過の銘柄の行、線は中央値に合わせた後の実効の値。

    hit_rate_threshold は件数が DRIFT_HIT_RATE_MARGIN_REFERENCE_SAMPLES 以上の銘柄の線。
    それより件数の少ない銘柄は、幅を広げたもっと低い線で判定する（#3524）。
    n_evaluated はサンプル数の下限を満たして判定した銘柄の数（Warn の割合の分母、#1369）。
    """

    triggered: pd.DataFrame
    mae_threshold: float
    hit_rate_threshold: float
    n_evaluated: int = 0

    @property
    def triggered_share(self) -> float:
        """判定した銘柄のうち閾値超過の割合。判定した銘柄が無ければ 0。"""
        return len(self.triggered) / self.n_evaluated if self.n_evaluated else 0.0


def load_drift_thresholds() -> DriftThresholds:
    """system_config（drift.*）を優先し、無ければ環境変数、さらに無ければ既定値で読む。"""
    from src.utils.db.system_config import get_config_value

    def _get(key: str, env: str, default: str) -> str:
        return str(get_config_value(f"drift.{key}", os.environ.get(env, default)))

    return DriftThresholds(
        mae_threshold=float(_get("mae_threshold", "DRIFT_MAE_THRESHOLD", "0.02")),
        hit_rate_threshold=float(_get("hit_rate_threshold", "DRIFT_HIT_RATE_THRESHOLD", "0.45")),
        min_samples=int(_get("min_samples", "DRIFT_MIN_SAMPLES", "10")),
        mae_relative_ratio=float(
            _get("mae_relative_ratio", "DRIFT_MAE_RELATIVE_RATIO", DRIFT_MAE_RELATIVE_RATIO_DEFAULT)
        ),
        hit_rate_relative_margin=float(
            _get(
                "hit_rate_relative_margin",
                "DRIFT_HIT_RATE_RELATIVE_MARGIN",
                DRIFT_HIT_RATE_RELATIVE_MARGIN_DEFAULT,
            )
        ),
        warn_share=float(_get("warn_share", "DRIFT_WARN_SHARE", DRIFT_WARN_SHARE_DEFAULT)),
    )


def hit_rate_lines(
    eligible: pd.DataFrame, thresholds: DriftThresholds, base_line: float
) -> pd.Series:
    """銘柄ごとの Hit Rate の線。件数が基準より少ない銘柄だけ、幅を標本のぶれに合わせて広げる。

    日次のドリフトの記録の hit_rate_over の印も、この線で付ける（#3538）。
    """
    if eligible.empty:
        return pd.Series(base_line, index=eligible.index, dtype=float)
    n = eligible["n_samples"].astype(float).clip(lower=1.0)
    widen = (DRIFT_HIT_RATE_MARGIN_REFERENCE_SAMPLES / n).clip(lower=1.0) ** 0.5
    extra = thresholds.hit_rate_relative_margin * (widen - 1.0)
    return base_line - extra


def not_evaluated_line(n_symbols: int, min_samples: int, changed_at: datetime | None) -> str:
    """判定0銘柄の行を、境・最小サンプル数・銘柄数で書く（週報の印と Claude 講評の要約、#3404・#3593）。

    言葉は日次の検査の not_evaluated（版の境・最小サンプル数・届かない銘柄数）にそろえる。
    """
    boundary = "" if changed_at is None else f"版の境 {isoformat_utc(changed_at)} の後の"
    return (
        f"要注意の判定: 0銘柄（{boundary}採点が最小サンプル数 {int(min_samples)}"
        f" に届かない {int(n_symbols)} 銘柄）"
    )


def select_drifted_symbols(summary: pd.DataFrame, thresholds: DriftThresholds) -> DriftSelection:
    """drift_summary の表から、サンプル数の下限を満たし実効の線を超えた銘柄を選ぶ。"""
    eligible = summary[summary["n_samples"] >= thresholds.min_samples]
    mae_threshold = thresholds.mae_threshold
    hit_rate_threshold = thresholds.hit_rate_threshold
    if not eligible.empty:
        # 全銘柄の MAE が同じ水準で高いときに全件が超えないよう、線を全銘柄の中央値の倍率まで上げる（#1020）
        mae_threshold = max(
            mae_threshold,
            float(eligible["mean_abs_error"].median()) * thresholds.mae_relative_ratio,
        )
        # 全銘柄の Hit Rate が同じ水準で低いときに半数が超えないよう、線を中央値から幅を引いた値まで下げる（#1045）
        hit_rate_threshold = min(
            hit_rate_threshold,
            float(eligible["direction_accuracy"].median()) - thresholds.hit_rate_relative_margin,
        )
    lines = hit_rate_lines(eligible, thresholds, hit_rate_threshold)
    triggered = eligible[
        (eligible["mean_abs_error"] >= mae_threshold) | (eligible["direction_accuracy"] <= lines)
    ]
    return DriftSelection(
        triggered=triggered,
        mae_threshold=mae_threshold,
        hit_rate_threshold=hit_rate_threshold,
        n_evaluated=len(eligible),
    )
