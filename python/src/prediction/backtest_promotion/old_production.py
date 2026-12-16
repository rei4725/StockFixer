"""
見張りの5日に、旧 production の写しで同じ行を予想させ、新しいモデルと同じ窓の物差しを出す（#1729）。

戻すかは、入れ替え後の5日の新しいモデルの実測と、同じ (market, symbol, 基準の日) の行で
旧 production が出した予想とを比べて決める。取っておいた20日の旧 production の数字とは比べない
（窓が違うと、相場の向きで上下が決まってしまうため）。

予想は取っておいた期間の比べと同じ芯（ensemble_diff_ratio）と同じ行の作り方（feature_row）で出す。
重みは本番の名前で引く。基準の日は prediction_accuracy の突き合わせと同じく _base_bar_date で決め、
その日以前の最後の特徴量の行を使う。
"""

from __future__ import annotations

import os
from typing import Any, Optional

import pandas as pd

from src.prediction.backtest_promotion.holdout_rows import close_by_day, with_market_day
from src.prediction.backtest_promotion.judge import MIN_COVERAGE
from src.prediction.backtest_promotion.state import SWAP_PRODUCTION_NAMES, _production_for_backup
from src.prediction.base_bar_date import _base_bar_date
from src.prediction.baseline_metrics import baseline_metrics
from src.prediction.db import load_model_weights
from src.prediction.unified_ensemble import ensemble_diff_ratio, feature_row
from src.prediction.unified_model_pipeline import load_unified_model
from src.utils.db import load_raw_ohlcv, load_stock_features
from src.utils.logger import get_logger

logger = get_logger(__name__)

_HORIZON = 1
NO_BACKUPS = "旧 production の写しが無い"
UNREADABLE_BACKUPS = "旧 production の写しが読めない"
MISSING_BACKUPS = "旧 production の写しがそろわない"
NO_PREDICTIONS = "同じ行の旧 production の予想が出ない"
SHORT_PREDICTIONS = "同じ行の旧 production の予想が足りない"


def with_base_market_day(rows: pd.DataFrame) -> pd.DataFrame:
    """日の鍵（date）を「市場:取引日」にした写しを返す（#2159）。取引日は _base_bar_date で決める。

    jp と us は同じ predicted_at で書かれるので、時刻で束ねると市場の水準の差を銘柄の並べの腕に
    数える。鍵は勝ちの判定（holdout、#2157）と同じ形で、daily_rank_corr と prediction_std だけに効く。
    """
    days = [
        _base_bar_date(str(p), str(m)).strftime("%Y-%m-%d")
        for p, m in zip(rows["predicted_at"], rows["market"])
    ]
    return with_market_day(rows.assign(date=days))


def load_backup_models(backups: list[str]) -> list[tuple[str, Any]]:
    """写しから旧 production のモデルを読む。（重みを引く本番の名前, モデル）の並び。

    Raises:
        ValueError: 本番の写しでないパスがあるとき
        FileNotFoundError: 写しが無いとき
    """
    models = []
    for path in backups:
        production = _production_for_backup(path)
        name = os.path.splitext(os.path.basename(path))[0]
        models.append((production, load_unified_model(name, model_dir=os.path.dirname(path))))
    return models


def _old_ratio(
    latest_X: pd.DataFrame, price: float, market: str, symbol: str, models: list
) -> Optional[float]:
    """旧 production の予想の変化率。全モデルが例外か、使えるモデルが無ければ None。"""
    try:
        outcome = ensemble_diff_ratio(
            latest_X, price, market, symbol, _HORIZON, models, weights_fn=load_model_weights
        )
    except RuntimeError:
        logger.error(
            "旧 production の予想が全モデルで失敗したため行を飛ばす: market=%s symbol=%s",
            market,
            symbol,
            exc_info=True,
        )
        return None
    return None if outcome is None else outcome.diff_ratio


def _skip(skipped: dict, by_day: dict, reason: str, day_key: str, n: int = 1) -> None:
    """落ちた行を、全体と日ごと（市場:基準の日）の両方に数える（#3427）。"""
    skipped[reason] += n
    day = by_day.setdefault(day_key, {"no_features": 0, "no_price": 0, "no_prediction": 0})
    day[reason] += n


def _last_row_pos(row_days: pd.Series, base: pd.Timestamp) -> Optional[int]:
    """基準の日以前の最後の特徴量の行の位置。無ければ None。"""
    candidates = [i for i, d in enumerate(row_days) if pd.notna(d) and d <= base]
    return candidates[-1] if candidates else None


def _predict_symbol(
    market: str,
    symbol: str,
    group: pd.DataFrame,
    models: list,
    skipped: dict[str, int],
    by_day: dict[str, dict[str, int]],
) -> list[dict]:
    """1銘柄の行について、旧 production の予想を足した行を返す。"""
    bases = [pd.Timestamp(_base_bar_date(str(p), market)) for p in group["predicted_at"]]
    keys = [f"{market}:{b.strftime('%Y-%m-%d')}" for b in bases]
    df = load_stock_features(market, symbol, raise_on_error=True)
    if df is None or df.empty or "date" not in df.columns:
        for key in keys:
            _skip(skipped, by_day, "no_features", key)
        return []
    row_days = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    # 先に使う行を決め、値段はその行の日の最も古い日から読む。基準の日が休場日や週末だと、
    # 使う行の日は基準の日より前になるため（#3427）
    positions = [_last_row_pos(row_days, base) for base in bases]
    used = [pd.Timestamp(row_days.iloc[p]) for p in positions if p is not None]
    # 読めない銘柄は no_price に倒さず、特徴量と同じく例外にする（#2411）
    closes = (
        close_by_day(load_raw_ohlcv(market, symbol, start_date=min(used), raise_on_error=True))
        if used
        else {}
    )
    out = []
    for (_, row), pos, key in zip(group.iterrows(), positions, keys):
        if pos is None:
            _skip(skipped, by_day, "no_features", key)
            continue
        price = closes.get(pd.Timestamp(row_days.iloc[pos]))
        if price is None:
            _skip(skipped, by_day, "no_price", key)
            continue
        old = _old_ratio(feature_row(df, pos, market), price, market, symbol, models)
        if old is None:
            _skip(skipped, by_day, "no_prediction", key)
            continue
        out.append(
            {
                "market": market,
                "predicted_at": row["predicted_at"],
                "actual_ratio": float(row["actual_ratio"]),
                "new_ratio": float(row["predicted_ratio"]),
                "old_ratio": old,
            }
        )
    return out


def measure_old_production(backups: list[str], rows: pd.DataFrame) -> dict:
    """見張りの5日の行について、旧 production と新しいモデルの同じ行の物差しを出す。

    Args:
        backups: 旧 production の写しのパス（見張りの backups）
        rows: 入れ替え後の最初の5日の、採点済みの production の行
            （market, symbol, predicted_at, predicted_ratio, actual_ratio）

    Returns:
        dict。old・new は同じ行の baseline_metrics()、n_compared は比べた行の数。
        測れない回は old・new が None で、reason に理由（その回は戻さない）。

    Raises:
        Exception: 特徴量・値段の読み込みの失敗（DB の例外。見張りは残して次の夜にやり直す）
    """
    result: dict = {
        "n_watch_rows": int(len(rows)),
        "n_compared": 0,
        "need_rows": len(rows) * MIN_COVERAGE,
        "old": None,
        "new": None,
        "reason": None,
        "skipped": {"no_features": 0, "no_price": 0, "no_prediction": 0},
        # 落ちた行のある日だけ（市場:基準の日 → 理由ごとの数、#3427）
        "skipped_by_day": {},
    }
    if not backups:
        result["reason"] = NO_BACKUPS
        return result
    try:
        models = load_backup_models(backups)
    except Exception as e:
        logger.error("旧 production の写しを読めない: %s", backups, exc_info=True)
        result["reason"] = f"{UNREADABLE_BACKUPS}（{type(e).__name__}: {e}）"
        return result
    missing = sorted(set(SWAP_PRODUCTION_NAMES) - {name for name, _ in models})
    if missing:
        result["reason"] = f"{MISSING_BACKUPS}（無い: {missing}）"
        return result

    compared: list[dict] = []
    for (market, symbol), group in rows.groupby(["market", "symbol"], sort=True):
        compared += _predict_symbol(
            str(market), str(symbol), group, models, result["skipped"], result["skipped_by_day"]
        )
    result["n_compared"] = len(compared)
    if not compared:
        result["reason"] = NO_PREDICTIONS
        return result
    if len(compared) < result["need_rows"]:
        result["reason"] = (
            f"{SHORT_PREDICTIONS}（{len(compared)} 行、必要 {result['need_rows']:g} 行以上）"
        )
        return result
    table = with_base_market_day(pd.DataFrame(compared))
    result["old"] = baseline_metrics(table.rename(columns={"old_ratio": "predicted_ratio"}))
    result["new"] = baseline_metrics(table.rename(columns={"new_ratio": "predicted_ratio"}))
    return result
