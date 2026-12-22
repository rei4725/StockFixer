"""
correlation_risk.py — 相関ベースのポートフォリオリスク管理

保有銘柄間の動的相関行列（ローリングウィンドウ）を計算し、
実効分散度（ENC）が閾値を下回った場合に新規エントリーをブロックする。

ENC 式: ENC = N / (1 + avg_corr * (N-1))
  - N: 保有銘柄数
  - avg_corr: 銘柄間の平均絶対相関係数
  - ENC=N のとき完全分散、ENC=1 のとき完全相関
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from src.domain.split_steps import day_index, find_price_steps, is_pending_split
from src.trading.types import CorrelationGateResult
from src.utils.db._connection import _db_connection
from src.utils.logger import get_logger

logger = get_logger(__name__)

# N=2 では平均相関が 0 より大きければ ENC が必ず 2.0 を下回るため、
# 数えた銘柄が SMALL_N_MAX_COUNT 以下の日は平均相関をこの線と比べる（#3815）
SMALL_N_MAX_COUNT = 3
SMALL_N_MAX_AVG_CORRELATION = 0.5


class CorrelationDataUnavailable(Exception):
    """相関の計算に使う終値を DB から読めなかった（SQL の誤り・DB の不調など）。

    データが足りないだけ（新しい銘柄・行数不足）は空の表で返し、この例外にはしない。
    """


def _split_step_days(pivot: pd.DataFrame) -> dict[str, list[pd.Timestamp]]:
    """銘柄ごとの終値の窓で、比が分割・併合の比に近い段差の日を返し、WARNING に出す（#3288）。

    判定は domain/split_steps の is_pending_split に段差の日自身を最新の足として渡し、
    日の近さの条件を外して比の近さだけで見る（#3266 と同じ線）。
    """
    days = day_index(pivot.index)
    out: dict[str, list[pd.Timestamp]] = {}
    for sym in pivot.columns:
        steps = []
        for day, ratio in find_price_steps(pivot[sym].to_frame("Close")):
            step_day = np.datetime64(day, "D")
            if is_pending_split(step_day, ratio, step_day):
                steps.append((day, ratio))
        if not steps:
            continue
        logger.warning(
            "[corr] 分割の比の段差の日のリターンを相関の計算に入れない: %s (段差の日と比=%s)",
            sym,
            [(day, round(ratio, 4)) for day, ratio in steps],
        )
        step_set = {pd.Timestamp(day) for day, _ in steps}
        out[sym] = [ts for ts, d in zip(pivot.index, days) if d in step_set]
    return out


def _step_masked_returns(
    pivot: pd.DataFrame, step_days: dict[str, list[pd.Timestamp]]
) -> pd.DataFrame:
    """終値のリターンを取り、段差の日のリターンを欠けにしてから、欠けのある日を落とす。"""
    returns = pivot.pct_change()
    for sym, step_ts in step_days.items():
        if sym in returns.columns:
            returns.loc[returns.index.isin(step_ts), sym] = np.nan
    return returns.dropna()


def _load_recent_returns(symbols: list[str], market: str, window: int) -> pd.DataFrame:
    """market_data_raw から直近 window 日分の日足終値リターンを取得する。

    stock_features はラグ特徴量（Close_lag1 等）しか保存しないため生の終値を持たない。
    終値は生 OHLCV の market_data_raw.close から読み、日付（ts）で銘柄を揃える。
    """
    if not symbols:
        return pd.DataFrame()

    placeholders = ", ".join(["%s"] * len(symbols))
    query = f"""
        WITH ranked AS (
            SELECT symbol, ts, close,
                   ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY ts DESC) AS rn
            FROM market_data_raw
            WHERE market = %s
              AND timeframe = %s
              AND symbol IN ({placeholders})
              AND close IS NOT NULL
        )
        SELECT symbol, ts, close
        FROM ranked
        WHERE rn <= %s
        ORDER BY symbol, ts
    """

    try:
        with _db_connection() as con:
            df = pd.read_sql(query, con, params=[market, "1d"] + symbols + [window + 1])
    except Exception as e:
        # 空の表で返すとデータ不足と区別がつかず、ゲートが黙って素通しになる（#809）
        logger.error("相関計算用データ取得失敗: %s", e, exc_info=True)
        raise CorrelationDataUnavailable(repr(e)[:300]) from e

    if df.empty:
        return pd.DataFrame()

    pivot = df.pivot(index="ts", columns="symbol", values="close")
    # 記録待ちの分割の約 -50% の1本で相関が 0 に近づき、ゲートを素通りする（#3288）
    step_days = _split_step_days(pivot)
    # 日足の短い銘柄を残すと dropna() が全銘柄の行を落とし、ゲートが素通しになる（#1001）
    min_returns = max(2, window / 2)
    return_counts = pivot.count() - 1
    short_symbols = list(return_counts[return_counts < min_returns].index)
    if short_symbols:
        logger.warning(
            "[corr] 日足の本数が足りない銘柄を相関の計算から外す: %s (必要なリターン数>=%s)",
            short_symbols,
            min_returns,
        )
        pivot = pivot.drop(columns=short_symbols)
    if pivot.empty:
        return pd.DataFrame()
    returns = _step_masked_returns(pivot, step_days)
    # 日足の止まった銘柄は古い日付で本数がそろい、dropna() が共通の行を減らす（#1141）
    while len(returns) < min_returns and len(pivot.columns) > 1:
        last_dates = pd.Series({sym: pivot[sym].last_valid_index() for sym in pivot.columns})
        stale_symbols = list(last_dates[last_dates < last_dates.max()].index)
        if not stale_symbols:
            break
        logger.warning(
            "[corr] 日足の最後の日が古い銘柄を相関の計算から外す: %s (共通のリターン数=%d < %s)",
            stale_symbols,
            len(returns),
            min_returns,
        )
        pivot = pivot.drop(columns=stale_symbols).dropna(how="all")
        returns = _step_masked_returns(pivot, step_days)
    # 窓の途中で日足の欠けた銘柄は本数も最後の日もそろい、上の2つで外れない（#1254）
    while len(returns) < min_returns and len(pivot.columns) > 1:
        missing = pivot.iloc[-(window + 1) :].isna().sum()
        gap_symbols = list(missing[missing == missing.max()].index)
        if missing.max() == 0 or len(gap_symbols) == len(pivot.columns):
            break
        logger.warning(
            "[corr] 窓の中で日足の欠けが多い銘柄を相関の計算から外す: %s (欠けた日数=%d, 共通のリターン数=%d < %s)",
            gap_symbols,
            int(missing.max()),
            len(returns),
            min_returns,
        )
        pivot = pivot.drop(columns=gap_symbols).dropna(how="all")
        returns = _step_masked_returns(pivot, step_days)
    if len(returns) < min_returns and len(pivot.columns) > 1:
        # 数本の相関は大きく振れ、1本なら NaN になる。判定に使わずデータ不足として返す
        logger.warning(
            "[corr] 共通のリターンが足りないため相関の表を返さない: %s (共通のリターン数=%d < %s)",
            list(pivot.columns),
            len(returns),
            min_returns,
        )
        return pd.DataFrame()
    return returns


def compute_enc(corr_matrix: pd.DataFrame) -> tuple[float, float]:
    """相関行列から ENC と平均絶対相関係数を計算する。

    Returns:
        (enc, avg_correlation) のタプル
    """
    n = len(corr_matrix)
    if n <= 1:
        return float(n), 0.0

    mask = ~np.eye(n, dtype=bool)
    off_diag = corr_matrix.values[mask]
    avg_corr = float(np.mean(np.abs(off_diag)))

    enc = n / (1.0 + avg_corr * (n - 1))
    return enc, avg_corr


def filter_correlated_candidates(
    candidate_symbols: list[str],
    existing_symbols: list[str],
    market: str,
    window: int = 60,
    threshold: float = 0.7,
) -> tuple[list[str], list[str]]:
    """候補銘柄から既存ポジションと高相関な銘柄を除外する。

    直近 window 日の日次リターンから各候補と既存ポジションとのペアワイズ絶対相関を計算し、
    threshold を超える候補をブロックする。

    Args:
        candidate_symbols: 新規エントリー候補の銘柄コードリスト
        existing_symbols: 既存ポジションの銘柄コードリスト
        market: マーケット識別子
        window: 相関計算に使うローリングウィンドウ日数
        threshold: ブロック閾値（この値を超えると新規エントリーをブロック）

    Returns:
        (allowed_symbols, blocked_symbols) のタプル
    """
    if not candidate_symbols or not existing_symbols:
        return list(candidate_symbols), []

    all_symbols = list(set(candidate_symbols) | set(existing_symbols))
    try:
        returns = _load_recent_returns(all_symbols, market, window)
    except CorrelationDataUnavailable as e:
        logger.error(
            "[corr] 相関のデータを読めないため候補を全部止める (candidates=%s): %s",
            candidate_symbols,
            e,
        )
        return [], list(candidate_symbols)

    if returns.empty:
        logger.warning(
            "[corr] ペアワイズ相関計算用データ不足のためスキップ (candidates=%s)", candidate_symbols
        )
        return list(candidate_symbols), []

    existing_in_data = [s for s in existing_symbols if s in returns.columns]
    if not existing_in_data:
        return list(candidate_symbols), []

    allowed: list[str] = []
    blocked: list[str] = []

    for sym in candidate_symbols:
        if sym not in returns.columns:
            allowed.append(sym)
            continue

        max_corr = 0.0
        for existing in existing_in_data:
            if existing == sym:
                continue
            corr_val = returns[sym].corr(returns[existing])
            if not np.isnan(corr_val):
                max_corr = max(max_corr, abs(corr_val))

        if max_corr > threshold:
            logger.info(
                "[corr] ペアワイズ相関でブロック: %s (max_corr=%.2f > threshold=%.2f)",
                sym,
                max_corr,
                threshold,
            )
            blocked.append(sym)
        else:
            allowed.append(sym)

    if blocked:
        logger.warning(
            "[corr] ペアワイズ相関フィルタ: %d 銘柄ブロック, %d 銘柄通過 (threshold=%.2f)",
            len(blocked),
            len(allowed),
            threshold,
        )

    return allowed, blocked


def evaluate_correlation_gate(
    symbols: list[str],
    market: str,
    window: int = 20,
    enc_threshold: float = 2.0,
) -> CorrelationGateResult:
    """保有銘柄の相関ゲートを評価する。

    Args:
        symbols: 保有銘柄コードのリスト
        market: マーケット識別子
        window: ローリングウィンドウ日数
        enc_threshold: ENC の最低許容値（この値を下回ると新規エントリーをブロック）

    Returns:
        CorrelationGateResult — is_allowed=False の場合、新規買いをブロックすべき
    """
    n = len(symbols)

    if n < 2:
        return CorrelationGateResult(
            is_allowed=True,
            enc=float(n),
            enc_threshold=enc_threshold,
            avg_correlation=0.0,
            n_symbols=n,
            symbols=list(symbols),
        )

    try:
        returns = _load_recent_returns(symbols, market, window)
    except CorrelationDataUnavailable as e:
        failure = f"相関のデータを読めないため新規エントリーを止める: {e}"
        logger.error("[corr] %s", failure)
        # 測っていない ENC・平均相関を銘柄数や 0.0 で補わない（#2820）
        return CorrelationGateResult(
            is_allowed=False,
            enc=None,
            enc_threshold=enc_threshold,
            avg_correlation=None,
            n_symbols=n,
            symbols=list(symbols),
            reason=failure,
        )

    if returns.empty or len(returns.columns) < 2:
        logger.warning("[corr] リターンデータ不足のため相関ゲートをスキップ (symbols=%s)", symbols)
        return CorrelationGateResult(
            is_allowed=True,
            enc=None,
            enc_threshold=enc_threshold,
            avg_correlation=None,
            n_symbols=n,
            symbols=list(symbols),
            reason="リターンデータ不足のためスキップ",
        )

    corr_matrix = returns.corr()
    enc, avg_corr = compute_enc(corr_matrix)

    # 記録は ENC を数えた銘柄を写すので、日足の足りない外した保有は数えない（#2975）
    counted = [s for s in symbols if s in returns.columns]
    dropped = [s for s in symbols if s not in returns.columns]
    n_counted = len(counted)
    dropped_note = f", 外した銘柄={dropped}" if dropped else ""

    small_n = n_counted <= SMALL_N_MAX_COUNT
    if small_n:
        is_allowed = avg_corr <= SMALL_N_MAX_AVG_CORRELATION
    else:
        is_allowed = enc >= enc_threshold
    if small_n:
        op = "<=" if is_allowed else ">"
        line = f"平均相関={avg_corr:.2f} {op} 線={SMALL_N_MAX_AVG_CORRELATION:.2f}"
        detail = f"銘柄数={n_counted}, ENC={enc:.2f}{dropped_note}"
    else:
        op = ">=" if is_allowed else "<"
        line = f"ENC={enc:.2f} {op} 閾値={enc_threshold:.2f}"
        detail = f"銘柄数={n_counted}, 平均相関={avg_corr:.2f}{dropped_note}"
    reason: Optional[str] = None
    if not is_allowed:
        reason = f"{line} ({detail})"
        logger.warning("[corr] 相関リスク上昇検知: %s → 新規エントリーをブロック", reason)
    else:
        logger.info("[corr] 相関ゲート通過: %s (%s)", line, detail)

    return CorrelationGateResult(
        is_allowed=is_allowed,
        enc=enc,
        enc_threshold=enc_threshold,
        avg_correlation=avg_corr,
        n_symbols=n_counted,
        symbols=counted,
        reason=reason,
    )
