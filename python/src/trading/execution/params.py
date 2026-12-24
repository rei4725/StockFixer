"""発注パラメータ算出: 動的閾値・Kelly 入力・分割比率・注文種別判定。"""

from dataclasses import replace
from datetime import datetime, timezone

import pandas as pd

from config.settings import (
    BUY_THRESHOLD,
    LIMIT_ORDER_AVG_VOLUME_THRESHOLD,
    LIMIT_ORDER_LOOKBACK_DAYS,
    LIMIT_ORDER_PRICE_BUFFER,
    LIMIT_ORDER_SPREAD_PROXY_THRESHOLD,
)
from src.domain.limit_order_rules import plan_limit_order
from src.domain.market_close import MARKET_CLOSE as _MARKET_CLOSE
from src.domain.ports import MarketDataPort, PredictionResultRepository
from src.domain.threshold_floor import floor_base_threshold
from src.domain.threshold_scale import (
    DEFAULT_MAX_SCALE,
    DEFAULT_MIN_SCALE,
    NEUTRAL_SCALE,
    latest_threshold_scale,
)
from src.domain.trading_rules import THRESHOLD_SCALE_MAX as _THRESHOLD_SCALE_MAX
from src.domain.trading_rules import THRESHOLD_SCALE_MIN as _THRESHOLD_SCALE_MIN
from src.domain.trading_rules import THRESHOLD_SCALE_MIN_ROWS as _THRESHOLD_SCALE_MIN_ROWS
from src.trading.brokers.base import OrderSide, OrderType
from src.trading.types import TradingGateStatus
from src.utils.data_path_utils import get_ticker
from src.utils.logger import get_logger
from src.utils.optimal_params_loader import OptimalParamsUnreadableError, get_optimal_params

from .stats import OrderExecutionStats

logger = get_logger(__name__)

# 閾値の既定値を使った印。runner はこの印で新規を止め、エラーに数える（#932・#1214）
_PARAMS_UNREADABLE_COL = "optimal_params_unreadable"

# 閾値の倍率に読む予想の回の数。窓 20 の rolling std と、その前日までの基準を出せる長さ（#3854）
_SCALE_HISTORY_RUNS = 60


def _compute_market_threshold_scale(predictions: pd.DataFrame) -> float:
    """当日の予測分布から実運用の閾値スケールを決定する。"""
    if predictions.empty or "diff_ratio" not in predictions.columns:
        return 1.0

    abs_diff = pd.to_numeric(predictions["diff_ratio"], errors="coerce").abs().dropna()
    if len(abs_diff) < _THRESHOLD_SCALE_MIN_ROWS:
        return 1.0

    median_abs = float(abs_diff.median())
    dispersion = float(abs_diff.std())
    if median_abs <= 0 or pd.isna(dispersion) or dispersion <= 0:
        return 1.0

    raw_scale = dispersion / median_abs
    return float(min(_THRESHOLD_SCALE_MAX, max(_THRESHOLD_SCALE_MIN, raw_scale)))


def _read_optimal_params(market: str, symbol: str, what: str) -> tuple[dict | None, bool]:
    """optimal_params.json が読めない日は ERROR を出し、未登録と同じく None で続ける（#1214）。

    Returns:
        (params, readable) — 読めなかったときは (None, False)
    """
    try:
        return get_optimal_params(market, symbol), True
    except OptimalParamsUnreadableError:
        logger.error(
            "[exec] %s: optimal_params.json が読めない。既定の%sで続ける",
            symbol,
            what,
            exc_info=True,
        )
        return None, False


def _base_threshold_with_readable(market: str, symbol: str) -> tuple[float, bool]:
    params, readable = _read_optimal_params(market, symbol, "閾値")
    raw_threshold = params.get("threshold") if params else None
    try:
        threshold = float(raw_threshold) if raw_threshold is not None else 0.0
    except (TypeError, ValueError):
        threshold = 0.0

    # 床はバックテストの make_signal と同じ domain の関数（#3858）
    return floor_base_threshold(threshold, BUY_THRESHOLD), readable


def _resolve_base_threshold(market: str, symbol: str) -> float:
    """銘柄別の最適閾値を取得し、未設定時・読めない日は既定値にフォールバックする。"""
    return _base_threshold_with_readable(market, symbol)[0]


def _block_new_if_params_unreadable(
    predictions: pd.DataFrame, gate_status: TradingGateStatus, stats: OrderExecutionStats
) -> TradingGateStatus:
    """閾値を既定値で決めた日は、新規（買い・ショート）を止めてエラーに数える（#932・#1214）。

    決済（予想の売り・SHORT_COVER）はゲートによらず出るので、保有は手放せる。
    """
    if _PARAMS_UNREADABLE_COL not in predictions.columns:
        return gate_status
    unreadable = predictions[_PARAMS_UNREADABLE_COL].astype(bool)
    if not unreadable.any():
        return gate_status
    reason = "optimal_params.json が読めないため既定の閾値で決済だけ行う"
    logger.error("[exec] %s（新規は止める）", reason)
    stats["errors"] += 1
    # 止めた理由を stats と 8:50 の記録に残し、注文の失敗と見分ける（#2191）
    symbols = sorted({str(s) for s in predictions.loc[unreadable, "symbol"]})
    head = f"、先頭 {symbols[0]}" if symbols else ""
    stats["params_unreadable_reason"] = f"{reason}（読めない銘柄 {len(symbols)}件{head}）"
    return replace(gate_status, is_allowed=False, reason=gate_status.reason or reason)


def _load_scale_history(prediction_repo: PredictionResultRepository, market: str) -> pd.DataFrame:
    """閾値の倍率に使う、銘柄ごとの直近の h1 の予想の系列を読む（#3854）。

    読めない日は空を返し、倍率を 1.0 にして発注は止めない。
    """
    try:
        return prediction_repo.recent_h1_ratios(market, runs=_SCALE_HISTORY_RUNS)
    except Exception:
        logger.error("[exec] 予想の系列を読めない。閾値の倍率は 1.0 で続ける", exc_info=True)
        return pd.DataFrame(columns=["symbol", "predicted_at", "diff_ratio"])


def _symbol_scale(today: pd.Series, past: pd.DataFrame | None) -> float:
    today_ratio = pd.to_numeric(pd.Series([today.get("diff_ratio")]), errors="coerce")
    if today_ratio.isna().all():
        return NEUTRAL_SCALE
    if past is None or past.empty:
        return latest_threshold_scale(today_ratio)
    today_at = str(today.get("predicted_at") or "")
    past = past[past["predicted_at"].astype(str) != today_at].sort_values("predicted_at")
    pred = pd.concat(
        [pd.to_numeric(past["diff_ratio"], errors="coerce"), today_ratio], ignore_index=True
    ).dropna()
    return latest_threshold_scale(pred.reset_index(drop=True))


def _attach_threshold_scale(predictions: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """銘柄ごとに、直近の h1 の予想の系列＋今日の予想から閾値の倍率を付ける（#3854）。

    式はバックテストの make_signal と同じ domain の latest_threshold_scale。
    系列が足りない・読めない銘柄は 1.0（バックテストの fillna(1.0) と同じ）。
    """
    enriched = predictions.copy()
    if enriched.empty:
        enriched["threshold_scale"] = pd.Series(dtype=float)
        return enriched
    groups: dict[str, pd.DataFrame] = {}
    if not history.empty and {"symbol", "predicted_at", "diff_ratio"} <= set(history.columns):
        groups = {str(k): g for k, g in history.groupby(history["symbol"].astype(str))}
    scales = []
    for _, row in enriched.iterrows():
        try:
            scales.append(_symbol_scale(row, groups.get(str(row["symbol"]))))
        except Exception:
            logger.error(
                "[exec] %s: 閾値の倍率を出せない。1.0 で続ける", row["symbol"], exc_info=True
            )
            scales.append(NEUTRAL_SCALE)
    enriched["threshold_scale"] = scales
    return enriched


def threshold_scale_summary(predictions: pd.DataFrame) -> float:
    """記録に残す閾値の倍率の代表値（銘柄ごとの倍率の中央値、#3854）。"""
    if predictions.empty or "threshold_scale" not in predictions.columns:
        return NEUTRAL_SCALE
    scales = pd.to_numeric(predictions["threshold_scale"], errors="coerce").dropna()
    return float(scales.median()) if not scales.empty else NEUTRAL_SCALE


def threshold_scale_spread(predictions: pd.DataFrame) -> dict[str, float | int | None]:
    """記録に残す閾値の倍率の散らばり（#3861）。判定には使わない。

    最小・最大・床（DEFAULT_MIN_SCALE 以下）と天井（DEFAULT_MAX_SCALE 以上）の銘柄の数・
    数えた銘柄の数を返す。列が無い・数えられる値が無いときは全部 None。
    """
    spread: dict[str, float | int | None] = {
        "threshold_scale_min": None,
        "threshold_scale_max": None,
        "threshold_scale_at_floor_count": None,
        "threshold_scale_at_cap_count": None,
        "threshold_scale_n": None,
    }
    if predictions.empty or "threshold_scale" not in predictions.columns:
        return spread
    scales = pd.to_numeric(predictions["threshold_scale"], errors="coerce").dropna()
    if scales.empty:
        return spread
    spread["threshold_scale_min"] = float(scales.min())
    spread["threshold_scale_max"] = float(scales.max())
    spread["threshold_scale_at_floor_count"] = int((scales <= DEFAULT_MIN_SCALE).sum())
    spread["threshold_scale_at_cap_count"] = int((scales >= DEFAULT_MAX_SCALE).sum())
    spread["threshold_scale_n"] = int(len(scales))
    return spread


def _attach_dynamic_thresholds(predictions: pd.DataFrame) -> pd.DataFrame:
    """予測結果に実運用用の動的閾値列を付与する。

    倍率は _attach_threshold_scale が先に付けた threshold_scale 列を使い、無ければ 1.0（#3854）。
    """
    if predictions.empty:
        return predictions.copy()

    if "threshold_scale" in predictions.columns:
        scale = pd.to_numeric(predictions["threshold_scale"], errors="coerce").fillna(NEUTRAL_SCALE)
    else:
        scale = pd.Series(NEUTRAL_SCALE, index=predictions.index)
    threshold_cache: dict[tuple[str, str], tuple[float, bool]] = {}

    def _cached(row: pd.Series) -> tuple[float, bool]:
        key = (str(row["market"]), str(row["symbol"]))
        if key not in threshold_cache:
            threshold_cache[key] = _base_threshold_with_readable(*key)
        return threshold_cache[key]

    enriched = predictions.copy()
    enriched["base_threshold"] = enriched.apply(lambda row: _cached(row)[0], axis=1)
    if not all(readable for _, readable in threshold_cache.values()):
        enriched[_PARAMS_UNREADABLE_COL] = enriched.apply(lambda row: not _cached(row)[1], axis=1)
    enriched["threshold_scale"] = scale
    enriched["effective_buy_threshold"] = enriched["base_threshold"] * scale
    enriched["effective_sell_threshold"] = -enriched["effective_buy_threshold"]
    return enriched


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _drop_unclosed_rows(hist: pd.DataFrame, market: str) -> pd.DataFrame:
    """市場の引けより前なら、その市場の今日以降の足を落とす（#2112）。

    9:00 以後の補完の回では最後の行が寄りから数分の場中の足になり、平均出来高と
    値幅を下げる。バックテストは約定の日を含まない前の足で判定するのでそろえる。
    """
    if hist.empty or market not in _MARKET_CLOSE:
        return hist
    tz, close_time = _MARKET_CLOSE[market]
    local_now = _utcnow().astimezone(tz)
    if local_now.time() >= close_time:
        return hist
    try:
        index = pd.DatetimeIndex(pd.to_datetime(hist.index))
    except (TypeError, ValueError):
        return hist
    if index.tz is not None:
        index = index.tz_localize(None)
    unclosed = index.normalize() >= pd.Timestamp(local_now.date())
    return hist[~unclosed]


def _load_execution_metrics(
    market: str, symbol: str, market_data: MarketDataPort | None
) -> tuple[float | None, float | None]:
    if market_data is None:
        return None, None
    ticker = get_ticker(market, symbol)
    # 今日の場中の足を落としても前の足が5本残るよう、週末を挟む分だけ広く取る（#2112）
    hist = market_data.get_ohlcv(ticker, period=f"{LIMIT_ORDER_LOOKBACK_DAYS + 5}d")
    if hist.empty:
        return None, None
    hist = _drop_unclosed_rows(hist, market)
    if hist.empty:
        return None, None

    recent = hist.tail(LIMIT_ORDER_LOOKBACK_DAYS).copy()
    if recent.empty:
        return None, None

    avg_volume = None
    if "Volume" in recent.columns:
        volume_series = pd.to_numeric(recent["Volume"], errors="coerce").dropna()
        if not volume_series.empty:
            avg_volume = float(volume_series.mean())

    spread_proxy = None
    if {"High", "Low", "Close"}.issubset(recent.columns):
        close = pd.to_numeric(recent["Close"], errors="coerce")
        high = pd.to_numeric(recent["High"], errors="coerce")
        low = pd.to_numeric(recent["Low"], errors="coerce")
        range_ratio = ((high - low) / close.replace(0, pd.NA)).dropna()
        if not range_ratio.empty:
            spread_proxy = float(range_ratio.mean())

    return avg_volume, spread_proxy


def _resolve_kelly_params(
    market: str, symbol: str
) -> tuple[float | None, float | None, float | None]:
    """BT実績の Kelly 入力値を optimal_params.json から取得する。
    未登録・値が 0 以下・NaN の場合は None を返し、RiskManager のデフォルト値を使用させる。
    ただし win_rate が 0 で avg_loss が正（取引があり全部負けた）の場合は win_rate を 0.0 で
    返し、Kelly を 0 にして新規を見送らせる（#1259）。

    Returns:
        (win_rate, avg_win, avg_loss) — 各値が使用不能な場合は None
    """
    params, _ = _read_optimal_params(market, symbol, "Kelly の入力")
    metrics = params.get("metrics", {}) if params else {}

    def _extract(key: str) -> float | None:
        v = metrics.get(key)
        try:
            fv = float(v)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None
        return fv if fv > 0.0 else None

    win_rate, avg_win, avg_loss = _extract("win_rate"), _extract("avg_win"), _extract("avg_loss")
    if win_rate is None and avg_loss is not None:
        raw_win_rate: float | None
        try:
            raw_win_rate = float(metrics.get("win_rate"))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            raw_win_rate = None
        if raw_win_rate == 0.0:
            win_rate = 0.0
    return win_rate, avg_win, avg_loss


# R-308: 分割エントリー/エグジット（確信度連動）
_SPLIT_HIGH_CONFIDENCE = 0.80
_SPLIT_LOW_CONFIDENCE = 0.50


def _calc_split_ratio(confidence_ratio: float) -> float:
    """確信度に応じた発注比率を返す（R-308）。

    Returns:
        1.0: confidence_ratio >= 0.80 → 全量発注
        0.5: 0.50 <= confidence_ratio < 0.80 → 1/2 発注
        0.0: confidence_ratio < 0.50 → 見送り
    """
    if confidence_ratio >= _SPLIT_HIGH_CONFIDENCE:
        return 1.0
    elif confidence_ratio >= _SPLIT_LOW_CONFIDENCE:
        return 0.5
    else:
        return 0.0


def _apply_split_qty(qty: int, split_ratio: float, lot: int = 100) -> int:
    """分割比率を株数に適用し、市場別の最低売買単位（lot）に丸める。"""
    return max(lot, int(qty * split_ratio // lot) * lot)


def _choose_order_params(
    market: str,
    symbol: str,
    side: OrderSide,
    current_price: float,
    market_data: MarketDataPort | None = None,
) -> tuple[OrderType, float, str, str]:
    """流動性指標から成行/指値・寄付/引けを自動判定する（R-103 拡張: R-405）。

    Returns:
        (OrderType, limit_price, reason_string, order_session)
        order_session: "open"（寄付）または "close"（引け）
    """
    avg_volume, spread_proxy = _load_execution_metrics(market, symbol, market_data)

    # 判定はバックテストと同じ domain の関数で行う（#1418）
    plan = plan_limit_order(
        market,
        side in (OrderSide.BUY, OrderSide.SHORT_COVER),
        current_price,
        avg_volume,
        spread_proxy,
        LIMIT_ORDER_AVG_VOLUME_THRESHOLD,
        LIMIT_ORDER_SPREAD_PROXY_THRESHOLD,
        LIMIT_ORDER_PRICE_BUFFER,
    )
    if not plan.is_limit:
        return OrderType.MARKET, 0.0, "market", "open"
    return OrderType.LIMIT, plan.limit_price, ", ".join(plan.reasons), plan.session
