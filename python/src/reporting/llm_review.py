"""
Claude 週次レビュー講評生成モジュール

週次の予測精度（ドリフト）と paper/real 乖離の指標を Claude に渡し、
「今週の総評・懸念点・推奨アクション」を日本語で生成する。

LLM バックエンドは合成ルートが TextReviewPort として注入する（#741）。
LLM_REVIEW_ENABLED=False（既定）または生成失敗時は None を返し、呼び出し元は
講評なしで週次レポートを送信する（graceful degradation）。
実弾の発注判断には一切関与しない（読み取り専用の講評のみ）。
"""

from datetime import datetime
from typing import Optional

import pandas as pd

from config.settings import LLM_REVIEW_ENABLED, LLM_REVIEW_MAX_TOKENS, LLM_REVIEW_MODEL
from src.domain.ports import TextReviewPort
from src.reporting import drift_thresholds
from src.reporting.accuracy_mean import weighted_accuracy_mean
from src.utils.logger import get_logger

logger = get_logger(__name__)

_SYSTEM_PROMPT = (
    "あなたは経験豊富な株式トレーディングシステムのアナリストです。"
    "週次の予測精度とpaper/real約定乖離の指標が与えられます。"
    "投資判断ではなく、システム運用者向けの観察コメントを述べてください。"
    "次の3点を簡潔な日本語の箇条書きで答えてください: "
    "(1)今週の総評 (2)懸念点 (3)推奨アクション。"
    "与えられた数値のみを用い、推測の数値を作らないこと。"
    "前置きや締めの挨拶は不要です。"
)

# Claude に渡す要注意銘柄の最大件数（トークン節約）
_MAX_SYMBOLS = 10


def _drift_lines(accuracy_df: pd.DataFrame, changed_at: Optional[datetime]) -> list[str]:
    """要注意の銘柄の行を、日次のドリフト検査・週報の印と同じ物差しで書く（#3593）。

    最小サンプル数に届かない銘柄を外し、線を全銘柄の中央値に合わせる（select_drifted_symbols）。
    判定した銘柄が0なら並びの代わりに判定0銘柄の1行を書く。選べなければ要注意の行を省く。
    """
    try:
        thresholds = drift_thresholds.load_drift_thresholds()
    except Exception:
        logger.error("[llm_review] ドリフトの線を読めず既定の線で要注意を選ぶ", exc_info=True)
        thresholds = drift_thresholds.DriftThresholds()
    try:
        selection = drift_thresholds.select_drifted_symbols(accuracy_df, thresholds)
    except Exception:
        logger.error("[llm_review] 要注意の銘柄を選べず要約から省く", exc_info=True)
        return []
    if selection.n_evaluated == 0:
        return [
            drift_thresholds.not_evaluated_line(
                len(accuracy_df), thresholds.min_samples, changed_at
            )
        ]
    if selection.triggered.empty:
        return [
            f"要注意の銘柄: なし（判定した {selection.n_evaluated} 銘柄のうち線を超えた銘柄なし）"
        ]
    worst = selection.triggered.sort_values("direction_accuracy", ascending=True).head(_MAX_SYMBOLS)
    lines = ["方向正解率の低い銘柄（要注意・低い順）:"]
    for _, row in worst.iterrows():
        acc = float(row.get("direction_accuracy", 0.0))
        err = float(row.get("mean_abs_error", 0.0))
        n = int(row.get("n_samples", 0))
        lines.append(
            f"- {row['market']}/{row['symbol']}: 正解率{acc:.1%}, 平均誤差{err:.4f}, N={n}"
        )
    return lines


def _build_metrics_digest(
    accuracy_df: pd.DataFrame,
    diff_summary: Optional[dict],
    horizon: int,
    *,
    changed_at: Optional[datetime] = None,
    drift_df: Optional[pd.DataFrame] = None,
) -> str:
    """指標を Claude 用のコンパクトなテキストに整形する。

    changed_at は production の版の境。判定0銘柄の行に書く（#3593）。
    drift_df は要注意の行の判定に使う表。週報は日次のドリフト検査と同じ直近
    DRIFT_RECENT_N 件の表を渡す。None なら accuracy_df で判定する（#3878）。
    """
    lines = [f"対象ホライズン: {horizon}日"]

    # n_samples があれば件数で重み付けする（#3638）
    mean_acc = weighted_accuracy_mean(accuracy_df)
    lines.append(f"全体平均方向正解率: {mean_acc:.1%}（{len(accuracy_df)}銘柄）")

    lines.extend(_drift_lines(accuracy_df if drift_df is None else drift_df, changed_at))

    tracked = diff_summary.get("tracked_count", 0) if diff_summary else 0
    if diff_summary and tracked > 0:
        # 件数が0のときの平均はアダプタが 0.0 で補った値なので、測った値として渡さない（#2798）
        has_paper_fills = diff_summary.get("paper_filled_count", tracked) > 0
        has_comparable = diff_summary["comparable_count"] > 0
        no_comparable = "N/A（比べられる約定なし）"
        paper_slip = (
            f"{diff_summary['avg_paper_slippage']:.3%}"
            if has_paper_fills
            else "N/A（約定したペーパーなし）"
        )
        real_slip = f"{diff_summary['avg_real_slippage']:.3%}" if has_comparable else no_comparable
        diff_ratio = (
            f"{diff_summary['avg_abs_diff_ratio']:.3%}" if has_comparable else no_comparable
        )
        lines.append("paper/real 乖離（直近7日）:")
        lines.append(
            f"- tracked={tracked}件, "
            f"comparable={diff_summary['comparable_count']}件, "
            f"平均paper slippage={paper_slip}, "
            f"平均real slippage={real_slip}, "
            f"平均乖離率={diff_ratio}"
        )

    return "\n".join(lines)


def generate_weekly_review(
    accuracy_df: Optional[pd.DataFrame],
    diff_summary: Optional[dict] = None,
    horizon: int = 1,
    *,
    review_port: TextReviewPort,
    changed_at: Optional[datetime] = None,
    drift_df: Optional[pd.DataFrame] = None,
) -> Optional[str]:
    """週次指標から Claude の講評を生成する。

    Args:
        accuracy_df: AnalyticsQuery.drift_summary() の戻り値 DataFrame
        diff_summary: paper/real 乖離サマリー dict（AnalyticsQuery.paper_real_diff_summary() の戻り値・任意）
        horizon: 対象ホライズン
        review_port: 講評を生成する LLM ポート（合成ルートが注入する）
        changed_at: production の版の境。判定0銘柄の行に書く（任意）
        drift_df: 要注意の行の判定に使う表（任意。None なら accuracy_df、#3878）

    Returns:
        講評テキスト。無効・データなし・API 失敗時は None。
    """
    if not LLM_REVIEW_ENABLED:
        return None
    if accuracy_df is None or accuracy_df.empty:
        logger.info("[llm_review] 精度データなしのため講評をスキップ")
        return None

    digest = _build_metrics_digest(
        accuracy_df, diff_summary, horizon, changed_at=changed_at, drift_df=drift_df
    )

    try:
        review = review_port.complete(
            system=_SYSTEM_PROMPT,
            user=digest,
            model=LLM_REVIEW_MODEL,
            max_tokens=LLM_REVIEW_MAX_TOKENS,
        ).strip()
        if review:
            logger.info("[llm_review] 講評生成完了（%d文字）", len(review))
            return review
        logger.warning("[llm_review] 空の講評が返却された")
        return None
    except Exception:
        logger.error("[llm_review] 講評生成でエラー", exc_info=True)
        return None
