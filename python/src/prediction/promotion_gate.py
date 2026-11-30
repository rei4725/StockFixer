"""
モデル昇格ゲート（R-302）

shadow モデルの Walk-Forward 成績が current モデルを上回った場合に
昇格可否を判定し、根拠をログ・JSON に記録する。

昇格判定基準（全条件を満たすこと）:
    1. Net Return: shadow > current（Walk-Forward fold 平均）
    2. MDD:        |shadow_mdd| < |current_mdd|（ドローダウン改善）
    3. Sharpe:     shadow >= current * 0.95（Sharpe は 5% 劣化まで許容）
    4. Hit Rate:   shadow の hit_rate_minus_majority（的中率 - 常に多い方の的中率）が
                    同じ窓の current 以上（#1985。測れないときは前の線 shadow >= 0.50）。
                    criteria には両モデルの daily_rank_corr も並べる
    5. 予想の MAE:  shadow の |predicted_ratio - actual_ratio| の平均が、同じ窓の
                    current の MAE 以下（criteria のキーは互換のため "slippage"。#1727）
    6. 予想のばらつき: shadow の予想が全銘柄でほぼ同じ値でないこと（#1602）

WF の要約に model_name の列が無いときは 1〜3 を比べられないとして判定から外し、
4 に「shadow の Hit Rate が current 以上」を足す（#1269）。

手動承認フラグ: require_manual_approval=True（デフォルト）の場合、
判定結果を JSON に保存するが実際のファイル操作は行わない。

A/B テスト連携:
    evaluate_promotion() は run_id を引数に取ることができ、
    experiment_runs テーブルから対象ランの情報を取得して判断根拠に含める。
    run_id が省略された場合は最新ランを使用する。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

from src.domain.daily_rank_corr_basis import DAILY_RANK_CORR_BASIS
from src.prediction.baseline_metrics import baseline_metrics
from src.prediction.challenger_window import (
    CHALLENGER_LABEL,
    ChallengerWindow,
    filter_comparable_challenger,
    filter_to_days,
)
from src.prediction.constant_prediction import CONSTANT_PREDICTION_STD, is_constant_prediction
from src.prediction.db import load_prediction_accuracy
from src.prediction.shadow_evaluation import DEFAULT_EVALUATION_DAYS, _with_market_day
from src.utils.data_path_utils import get_results_dir
from src.utils.db.experiment import load_experiment_runs
from src.utils.logger import get_logger
from src.utils.wf_summary import load_latest_wf_summary

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# 昇格基準の定数
# ---------------------------------------------------------------------------

# Net Return: shadow が current を上回ること（絶対比較）
_NET_RETURN_STRICT = True  # shadow > current（等号は不可）

# MDD: shadow の絶対値が current の絶対値を下回ること
_MDD_STRICT = True  # |shadow| < |current|（等号は不可）

# Sharpe: shadow >= current * (1 - _SHARPE_TOLERANCE)
_SHARPE_TOLERANCE = 0.05  # 5% 劣化まで許容

# Hit Rate: shadow の方向正解率が _HIT_RATE_FLOOR 以上
_HIT_RATE_FLOOR = 0.50

# 基準4の daily_rank_corr と基準6の prediction_std の束ね方の印 DAILY_RANK_CORR_BASIS（#2235）は、
# 採点の JSON と同じ値を src.domain.daily_rank_corr_basis の1か所で持つ（#2247）。
# 印の無い古い JSON は predicted_at ごと


# ---------------------------------------------------------------------------
# 戻り値型
# ---------------------------------------------------------------------------


@dataclass
class PromotionResult:
    """昇格判定結果。

    evaluate_promotion() の戻り値として使用する。
    criteria フィールドには各基準の詳細（actual / threshold / passed）を格納する。

    Attributes:
        shadow_model: shadow モデル名
        current_model: current モデル名
        evaluated_at: 評価実行日時（ISO 8601）
        eligible: 全昇格基準を満たしているか
        require_manual_approval: True の場合は手動承認が別途必要
        criteria: 各基準の詳細 dict
            {
              "net_return":  {"shadow": float, "current": float, "passed": bool},
              "mdd":         {"shadow": float, "current": float, "passed": bool},
              "sharpe":      {"shadow": float, "current": float,
                               "threshold": float, "passed": bool},
              "hit_rate":    {"shadow": float, "rule": str, "threshold" | "floor": float,
                               "shadow_minus_majority": float, "current_minus_majority": float,
                               "shadow_daily_rank_corr": float,
                               "current_daily_rank_corr": float, "passed": bool},
              "slippage":    {"shadow": float, "current": float, "passed": bool},
              "prediction_spread": {"shadow": float, "threshold": float, "passed": bool},
            }
        reason: 判定理由のサマリー文（1 行）
        run_ids: 判断に使用した run_id のリスト（A/B テスト連携）
        wf_source_file: 参照した Walk-Forward CSV ファイル名（デバッグ用）
    """

    shadow_model: str
    current_model: str
    evaluated_at: str
    eligible: bool
    require_manual_approval: bool
    criteria: dict
    reason: str
    run_ids: list[str] = field(default_factory=list)
    wf_source_file: Optional[str] = None
    # 判定には使わない物差し（#1309）: {"shadow": {...}, "current": {...}}
    baseline_metrics: dict = field(default_factory=dict)
    # baseline_metrics の日ごとの物差しの束ね方（#2235）
    daily_rank_corr_basis: str = DAILY_RANK_CORR_BASIS


# ---------------------------------------------------------------------------
# 内部ヘルパー
# ---------------------------------------------------------------------------


def _load_latest_wf_summary() -> tuple[Optional[pd.DataFrame], Optional[str]]:
    """最新の Walk-Forward サマリー CSV を (DataFrame, ファイル名) で返す。"""
    return load_latest_wf_summary(Path(get_results_dir()) / "backtest" / "walk_forward_reports")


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


def _strict(raise_on_error: bool) -> dict:
    """読み込みに渡す raise_on_error。既定（False）の呼び出しは引数を足さず今までの形のままにする。"""
    return {"raise_on_error": True} if raise_on_error else {}


def _load_model_window(
    model_name: str,
    horizon: int,
    window: Optional[ChallengerWindow] = None,
    raise_on_error: bool = False,
) -> pd.DataFrame:
    """指定モデルの直近 DEFAULT_EVALUATION_DAYS 日分の採点の行を全部読む（#958）。

    challenger のラベルは今の challenger の予想の行に絞り、window を渡したモデルは
    その challenger の行がある日に絞る（#1327）。どちらも production が変わった後の行だけに
    なる（#1559）。raise_on_error が True なら読み込みの例外を空の表にせず投げる（#2375）。
    """
    df = load_prediction_accuracy(
        horizon=horizon,
        limit=0,
        model_name=model_name,
        days=DEFAULT_EVALUATION_DAYS,
        **_strict(raise_on_error),
    )
    if model_name == CHALLENGER_LABEL:
        df, _ = filter_comparable_challenger(df)
    elif window is not None:
        df = filter_to_days(df, window)
    return df


def _challenger_window(
    shadow_model_name: str, horizon: int, raise_on_error: bool = False
) -> Optional[ChallengerWindow]:
    """shadow が challenger のラベルなら、今の challenger の窓（日数と件数）を返す。"""
    if shadow_model_name != CHALLENGER_LABEL:
        return None
    df = load_prediction_accuracy(
        horizon=horizon,
        limit=0,
        model_name=shadow_model_name,
        days=DEFAULT_EVALUATION_DAYS,
        **_strict(raise_on_error),
    )
    _, window = filter_comparable_challenger(df)
    return window


def _compute_hit_rate(
    model_name: str,
    horizon: int,
    window: Optional[ChallengerWindow] = None,
    raise_on_error: bool = False,
) -> Optional[float]:
    """prediction_accuracy テーブルから指定モデルの方向正解率を返す。"""
    df = _load_model_window(model_name, horizon, window, **_strict(raise_on_error))
    if df.empty or "direction_match" not in df.columns:
        return None
    if "model_name" in df.columns:
        df = df[df["model_name"] == model_name]
    if df.empty:
        return None
    return float(df["direction_match"].astype(float).mean())


def _compute_prediction_mae(
    model_name: str,
    horizon: int,
    window: Optional[ChallengerWindow] = None,
    raise_on_error: bool = False,
) -> Optional[float]:
    """prediction_accuracy テーブルから予想の MAE（|predicted_ratio - actual_ratio| の平均）を返す。

    window を渡すと、その challenger の窓の日に絞って測る（#1727）。
    """
    df = _load_model_window(model_name, horizon, window, **_strict(raise_on_error))
    if df.empty:
        return None
    if "model_name" in df.columns:
        df = df[df["model_name"] == model_name]
    if df.empty or "predicted_ratio" not in df.columns or "actual_ratio" not in df.columns:
        return None
    pred = pd.to_numeric(df["predicted_ratio"], errors="coerce")
    actual = pd.to_numeric(df["actual_ratio"], errors="coerce")
    diff = (pred - actual).abs()
    val = diff.mean()
    return float(val) if not pd.isna(val) else None


def _compute_baseline_metrics(
    model_name: str,
    horizon: int,
    window: Optional[ChallengerWindow] = None,
    raise_on_error: bool = False,
) -> dict:
    """prediction_accuracy から基準の的中率・MAE・順位相関・予想のばらつきを返す（#1309）。

    日ごとの物差し（prediction_std・daily_rank_corr）は、影の比べと同じく市場と取引日で
    束ねる（#2235）。1回の予想は jp と us を同じ predicted_at で書くため。
    """
    df = _load_model_window(model_name, horizon, window, **_strict(raise_on_error))
    if not df.empty and "model_name" in df.columns:
        df = df[df["model_name"] == model_name]
    return baseline_metrics(_with_market_day(df))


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


def _collect_run_ids(shadow_model: str, current_model: str) -> list[str]:
    """experiment_runs テーブルから両モデルの最新 run_id を収集する。"""
    run_ids: list[str] = []
    for model_name in [shadow_model, current_model]:
        df = load_experiment_runs(model_name=model_name, limit=5)
        if not df.empty and "run_id" in df.columns:
            run_ids.extend(df["run_id"].tolist()[:3])
    return run_ids


# ---------------------------------------------------------------------------
# パブリック API
# ---------------------------------------------------------------------------


def evaluate_promotion(
    shadow_model_name: str,
    current_model_name: str,
    horizon: int = 1,
    require_manual_approval: bool = True,
    shadow_run_id: Optional[str] = None,
    current_run_id: Optional[str] = None,
    raise_on_error: bool = False,
) -> PromotionResult:
    """shadow モデルの昇格可否を判定する。

    Walk-Forward 成績（Net Return / MDD / Sharpe）は最新の
    wf_summary_*.csv から取得する。model_name 列が CSV に存在する場合は
    それでフィルタする。ない場合は 3 つを比べられないとして passed を None にし
    eligible から外し、代わりに shadow の Hit Rate が current 以上であることを
    求める（#1269）。

    Hit Rate と予想の MAE は prediction_accuracy テーブルの shadow モデルの
    直近 DEFAULT_EVALUATION_DAYS 日分の全部の行から取得する。予想の MAE は
    current も同じ窓で測り、shadow が current 以下なら合格とする（#1727）。

    Args:
        shadow_model_name: 評価対象の shadow モデル名
        current_model_name: 比較基準の current モデル名
        horizon: 予測ホライズン（日）。prediction_accuracy のフィルタに使用
        require_manual_approval: True の場合、eligible=True でも手動承認が必要
        shadow_run_id: shadow モデルの run_id（省略時は最新を使用）
        current_run_id: current モデルの run_id（省略時は最新を使用）
        raise_on_error: True なら prediction_accuracy の読み込みの例外を空の表にせず投げ、
            読めない週を「基準未達」と分ける（#2375）。既定の False は今までどおり空として扱う

    Returns:
        PromotionResult: 判定結果（eligible + criteria + reason）
    """
    evaluated_at = datetime.now().isoformat()
    logger.info(
        f"昇格ゲート評価開始: shadow={shadow_model_name} current={current_model_name} "
        f"horizon={horizon}"
    )

    # --- Walk-Forward 成績 ---
    wf_df, wf_filename = _load_latest_wf_summary()
    # model_name の列が無い要約は両モデルに同じ平均を渡すことになり比べられない（#1269）
    wf_not_comparable = wf_df is not None and "model_name" not in wf_df.columns

    if wf_df is not None and not wf_not_comparable:
        shadow_net_return = _wf_mean(wf_df, shadow_model_name, "total_return")
        current_net_return = _wf_mean(wf_df, current_model_name, "total_return")
        shadow_mdd = _wf_mean(wf_df, shadow_model_name, "max_drawdown")
        current_mdd = _wf_mean(wf_df, current_model_name, "max_drawdown")
        shadow_sharpe = _wf_mean(wf_df, shadow_model_name, "sharpe_ratio")
        current_sharpe = _wf_mean(wf_df, current_model_name, "sharpe_ratio")
    else:
        shadow_net_return = None
        current_net_return = None
        shadow_mdd = None
        current_mdd = None
        shadow_sharpe = None
        current_sharpe = None

    # --- prediction_accuracy 成績 ---
    # challenger は今の版の予想の日だけ、current もその日だけで比べる（#1327）。
    # production が変わっていれば、変わり目より後の行だけにする（#1559）
    # 読み込みの失敗を「基準未達」にしないとき（週次学習の道）は例外を投げる（#2375）
    strict = _strict(raise_on_error)
    window = _challenger_window(shadow_model_name, horizon, raise_on_error=raise_on_error)
    paired: dict = {"window": window} if window is not None else {}
    shadow_hit_rate = _compute_hit_rate(shadow_model_name, horizon, **strict)
    shadow_mae = _compute_prediction_mae(shadow_model_name, horizon, **strict)
    current_mae = _compute_prediction_mae(current_model_name, horizon, **paired, **strict)
    current_hit_rate = (
        _compute_hit_rate(current_model_name, horizon, **paired, **strict)
        if wf_not_comparable
        else None
    )
    baseline_current = _compute_baseline_metrics(current_model_name, horizon, **paired, **strict)

    # --- 各基準の判定 ---
    # WF を比べられないときの 1〜3 の passed は None（判定に使わない）
    net_return_passed: Optional[bool]
    mdd_passed: Optional[bool]
    sharpe_passed: Optional[bool]
    # 1. Net Return
    if wf_not_comparable:
        net_return_passed = None
    elif shadow_net_return is not None and current_net_return is not None:
        net_return_passed = shadow_net_return > current_net_return
    else:
        net_return_passed = False
    criteria_net_return: dict = {
        "shadow": shadow_net_return,
        "current": current_net_return,
        "passed": net_return_passed,
    }

    # 2. MDD（絶対値が小さいほど良い）
    if wf_not_comparable:
        mdd_passed = None
    elif shadow_mdd is not None and current_mdd is not None:
        mdd_passed = abs(shadow_mdd) < abs(current_mdd)
    else:
        mdd_passed = False
    criteria_mdd: dict = {
        "shadow_abs": abs(shadow_mdd) if shadow_mdd is not None else None,
        "current_abs": abs(current_mdd) if current_mdd is not None else None,
        "passed": mdd_passed,
    }

    # 3. Sharpe（5% 劣化まで許容）
    sharpe_threshold: Optional[float] = None
    if wf_not_comparable:
        sharpe_passed = None
    elif shadow_sharpe is not None and current_sharpe is not None:
        sharpe_threshold = current_sharpe * (1.0 - _SHARPE_TOLERANCE)
        sharpe_passed = shadow_sharpe >= sharpe_threshold
    else:
        sharpe_passed = False
    criteria_sharpe: dict = {
        "shadow": shadow_sharpe,
        "current": current_sharpe,
        "threshold": sharpe_threshold,
        "passed": sharpe_passed,
    }

    if wf_not_comparable:
        note = f"WF の要約 {wf_filename} に model_name の列が無く比べられない"
        for c in (criteria_net_return, criteria_mdd, criteria_sharpe):
            c["note"] = note

    # 4. Hit Rate（常に多い方との差が同じ窓の current 以上。#1985）
    baseline_shadow = _compute_baseline_metrics(shadow_model_name, horizon, **strict)
    criteria_hit_rate = _hit_rate_criterion(
        shadow_hit_rate, current_hit_rate, baseline_shadow, baseline_current, wf_not_comparable
    )
    hit_rate_passed = criteria_hit_rate["passed"]
    if window is not None:
        criteria_hit_rate.update(window.as_dict())

    # 5. 予想の MAE（shadow <= 同じ窓の current。どちらかを測れなければ不合格。#1727）
    slippage_passed = (
        shadow_mae is not None and current_mae is not None and shadow_mae <= current_mae
    )
    criteria_slippage: dict = {
        "shadow": shadow_mae,
        "current": current_mae,
        "passed": slippage_passed,
    }

    # 6. 予想のばらつき（行が無く測れないときは 4・5 が落ちるので判定から外す）
    shadow_std = baseline_shadow.get("prediction_std")
    spread_passed = None if shadow_std is None else not is_constant_prediction(shadow_std)
    criteria_spread: dict = {
        "shadow": shadow_std,
        "threshold": CONSTANT_PREDICTION_STD,
        "passed": spread_passed,
    }

    criteria = {
        "net_return": criteria_net_return,
        "mdd": criteria_mdd,
        "sharpe": criteria_sharpe,
        "hit_rate": criteria_hit_rate,
        "slippage": criteria_slippage,
        "prediction_spread": criteria_spread,
    }

    eligible = all(c["passed"] for c in criteria.values() if c["passed"] is not None)

    # --- 判定理由サマリー ---
    failed_names = [name for name, c in criteria.items() if c["passed"] is False]
    if eligible:
        if require_manual_approval:
            reason = (
                f"全基準クリア（{shadow_model_name} は {current_model_name} を上回る）。"
                "手動承認待ち。"
            )
        else:
            reason = (
                f"全基準クリア（{shadow_model_name} は {current_model_name} を上回る）。"
                "自動昇格可能。"
            )
    else:
        reason = (
            f"昇格基準未達: {', '.join(failed_names)} が条件を満たしていない。"
            f"shadow={shadow_model_name} current={current_model_name}"
        )
    if wf_not_comparable:
        reason += (
            " WF の要約に model_name の列が無く net_return, mdd, sharpe は比べられないため、"
            "代わりに hit_rate が current 以上かで判定した。"
        )

    # --- A/B テスト run_id 収集 ---
    run_ids = _collect_run_ids(shadow_model_name, current_model_name)
    if shadow_run_id and shadow_run_id not in run_ids:
        run_ids.insert(0, shadow_run_id)
    if current_run_id and current_run_id not in run_ids:
        run_ids.insert(0, current_run_id)

    result = PromotionResult(
        shadow_model=shadow_model_name,
        current_model=current_model_name,
        evaluated_at=evaluated_at,
        eligible=eligible,
        require_manual_approval=require_manual_approval,
        criteria=criteria,
        reason=reason,
        run_ids=run_ids,
        wf_source_file=wf_filename,
        baseline_metrics={
            "shadow": baseline_shadow,
            "current": baseline_current,
        },
    )

    logger.info(
        f"昇格ゲート判定: eligible={eligible} reason={reason} "
        f"net_return={net_return_passed} mdd={mdd_passed} "
        f"sharpe={sharpe_passed} hit_rate={hit_rate_passed} slippage={slippage_passed} "
        f"mae shadow={shadow_mae} current={current_mae} "
        f"prediction_spread={spread_passed} 窓={window.as_dict() if window is not None else None}"
    )
    return result


def save_promotion_result(result: PromotionResult) -> str:
    """判定結果を JSON ファイルに保存し、ファイルパスを返す。

    保存先: results/promotion/YYYYMMDD_HHMMSS_promotion_result.json

    Args:
        result: evaluate_promotion() の戻り値

    Returns:
        保存したファイルの絶対パス文字列
    """
    promotion_dir = Path(get_results_dir()) / "promotion"
    promotion_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{ts}_promotion_result.json"
    dest = promotion_dir / filename

    payload = asdict(result)
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info(f"昇格判定結果を保存: {dest}")
    return str(dest)
