"""
取っておいた期間（直近 20 営業日）で、候補と今の production の予想を比べる。

予想は本番と同じ芯（ensemble_diff_ratio）と同じ行の作り方（feature_row）で出し、
物差しは両方の予想がそろった行だけで baseline_metrics() から出す。
発注する市場（jp）は全市場の線とは別に、比べられた行と行のある銘柄の数を線と比べる（#1693）。
銘柄の分母はウォッチリストの jp の銘柄の数で、段差で表から消えた銘柄の分も縮まない（#1701）。
行のある日の数も、東証の営業日の数を分母にして線と比べる（#1699）。
日ごとの勝ち越しの票は、jp の銘柄が線に届いた日だけで数える（#1714、daily_vote）。
全体の daily_rank_corr と prediction_std は市場と取引日ごとに束ねる（2.88.0 までは日ごと。#2157）。
定数の予想の確かめは、全市場の物差しに加えて jp の中の日ごとの標準偏差でも行う（#1718）。
最新の日については、本番の予想の関数とこの道の production の予想が一致するかを確かめる
（道の一致の検査）。prediction_accuracy に記録された production の予想との突き合わせは
参考として書くだけで、合否には使わない。
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import pandas as pd

from src.domain.jp_market_holidays import is_jp_business_day
from src.prediction.backtest_promotion.daily_vote import split_vote_days, vote_need_symbols
from src.prediction.backtest_promotion.holdout_rows import (
    both_metrics,
    close_by_day,
    daily_metrics,
    with_market_day,
)
from src.prediction.backtest_promotion.judge import (
    HOLDOUT_TRADING_DAYS,
    PATH_CHECK_SAMPLE,
    PATH_CHECK_TOL,
    judge_win,
)
from src.prediction.backtest_promotion.required_market import (
    REQUIRED_MARKET,
    load_watchlist_symbols,
    required_market_constant_reason,
    required_market_reasons,
)
from src.prediction.base_bar_date import _base_bar_date
from src.prediction.db import load_model_weights, load_prediction_accuracy
from src.prediction.types import (
    UNIFIED_PREDICTION_MODEL_NAMES,
    EnsembleOutcome,
    HoldoutEvaluation,
    PredictionResult,
    WinDecision,
)
from src.prediction.unified_ensemble import ensemble_diff_ratio, feature_row
from src.utils.db import get_all_symbols, get_target_dates, load_raw_ohlcv, load_stock_features
from src.utils.logger import get_logger

logger = get_logger(__name__)

_HORIZON = 1
_PATH_CHECK_FAILED = "道の一致の検査に落ちた"
_PATH_CHECK_NOTHING = "道の一致の検査で比べられた銘柄が無い（本番の予想が出ない）"
_PATH_CHECK_NO_JP = "道の一致の検査で jp の比べられた銘柄が無い"
# 発注する市場。ここを1銘柄も比べられなかった回は passed にしない（#1675）
_PATH_CHECK_REQUIRED_MARKET = REQUIRED_MARKET
# 道の一致の検査で銘柄を飛ばした理由
_PATH_SKIP_NO_BASE_PRICE = "no_base_price"
_PATH_SKIP_STALE = "stale_features"
_PATH_SKIP_LIVE_NONE = "live_none"
_PATH_SKIP_PRODUCTION_NONE = "production_none"
_PATH_SKIP_REASONS = (
    _PATH_SKIP_NO_BASE_PRICE,
    _PATH_SKIP_STALE,
    _PATH_SKIP_LIVE_NONE,
    _PATH_SKIP_PRODUCTION_NONE,
)
_DEGRADED_CANDIDATE = "候補のアンサンブルにモデルが欠けた行がある（{n} 行）"


def holdout_dates(feature_dates: pd.Series, n: int = HOLDOUT_TRADING_DAYS) -> list[pd.Timestamp]:
    """取っておく日を、重複なしの新しい方から n 個、古い順で返す。締め日はその先頭。

    Args:
        feature_dates: y が埋まった行の日付（銘柄をまたいだ重複があってよい）
        n: 取っておく日数

    Raises:
        ValueError: 日付が n 個に満たないとき
    """
    days = pd.to_datetime(pd.Series(feature_dates), errors="coerce").dropna().dt.normalize()
    unique = sorted(days.unique())
    if len(unique) < n:
        raise ValueError(f"y が埋まった日付が {len(unique)} 個しかない（{n} 個要る）")
    return [pd.Timestamp(d) for d in unique[-n:]]


def latest_holdout_dates(n: int = HOLDOUT_TRADING_DAYS) -> list[pd.Timestamp]:
    """stock_features で y が埋まった日付から、取っておく日を返す。"""
    return holdout_dates(pd.Series(get_target_dates()), n)


def _check_weight_names(models: list[tuple[str, Any]], label: str) -> None:
    """重みを引く名前が本番の名前であることを確かめる（入れ替えた後の本番の重みと同じにする）。"""
    unknown = [name for name, _ in models if name not in UNIFIED_PREDICTION_MODEL_NAMES]
    if unknown:
        raise ValueError(
            f"{label}の重みの名前が本番の名前ではない: {unknown}"
            f"（{UNIFIED_PREDICTION_MODEL_NAMES} のどれかにする）"
        )


class _WeightsRecorder:
    """load_model_weights を呼び、返った重みを名前ごとに集める（結果に小さく書くため）。"""

    def __init__(self) -> None:
        self.calls = 0
        self.sums: dict[str, float] = {}
        self.counts: dict[str, int] = {}
        self.vectors: set = set()

    def __call__(self, market: str, symbol: str, names: list[str]) -> list[float]:
        weights = load_model_weights(market, symbol, names)
        self.calls += 1
        self.vectors.add(tuple(zip(names, (round(float(w), 6) for w in weights))))
        for name, weight in zip(names, weights):
            self.sums[name] = self.sums.get(name, 0.0) + float(weight)
            self.counts[name] = self.counts.get(name, 0) + 1
        return weights

    def summary(self) -> dict:
        return {
            "calls": self.calls,
            "distinct": len(self.vectors),
            "mean": {name: self.sums[name] / self.counts[name] for name in sorted(self.sums)},
        }


def _production_outcome(
    latest_X: pd.DataFrame,
    price: float,
    market: str,
    symbol: str,
    models: list,
    weights_fn: Callable[[str, str, list[str]], list[float]],
) -> tuple[Optional[EnsembleOutcome], bool]:
    """production の予想。全モデルが例外なら (None, True) を返す（その行は飛ばす）。

    weights_fn は呼び出し元で渡す（既定値にすると定義の時に束縛され、差し替えが届かない）。
    """
    try:
        return (
            ensemble_diff_ratio(
                latest_X, price, market, symbol, _HORIZON, models, weights_fn=weights_fn
            ),
            False,
        )
    except RuntimeError:
        logger.error(
            "production の予想が全モデルで失敗したため行を飛ばす: market=%s symbol=%s",
            market,
            symbol,
            exc_info=True,
        )
        return None, True


def _path_check_quotas(universe: list[tuple[str, str]]) -> dict[str, int]:
    """道の一致の検査に使う銘柄の数を、銘柄のある市場で PATH_CHECK_SAMPLE を等しく分けて決める。

    割り切れない分は市場の名前の順に1つずつ足す（毎回同じ分け方にする）。
    """
    markets = sorted({market for market, _ in universe})
    base, extra = divmod(PATH_CHECK_SAMPLE, len(markets))
    return {market: base + (1 if i < extra else 0) for i, market in enumerate(markets)}


def _is_trading_weekday(day: pd.Timestamp, market: str) -> bool:
    """取っておいた日より後の日が取引日になりうるか。jp は東証の表、ほかは平日で見る"""
    if market == _PATH_CHECK_REQUIRED_MARKET:
        return is_jp_business_day(day.date())
    return day.weekday() < 5


def _snap_to_trading_day(
    base: Optional[str], market: str, market_days: list[pd.Timestamp]
) -> Optional[str]:
    """記録の基準の日を、その市場の取っておいた日のうち、その日以前の最後の取引日に寄せる。

    基準の日は暦の日で、月曜の朝の回は日曜、休場明けの朝の回は休場日になる（#3461）。
    取っておいた最後の日より後は、間に取引日になりうる日があれば寄せない（窓の外の記録）。

    Args:
        market_days: その市場の取っておいた日（昇順）
    """
    if base is None or not market_days:
        return None
    day = pd.Timestamp(base)
    earlier = [d for d in market_days if d <= day]
    if not earlier:
        return None
    snapped = earlier[-1]
    if snapped == market_days[-1] and snapped < day:
        between = pd.date_range(snapped + pd.Timedelta(days=1), day)
        if any(_is_trading_weekday(d, market) for d in between):
            return None
    return snapped.strftime("%Y-%m-%d")


def _recorded_reference(backtest_production: pd.DataFrame, n_days: int) -> dict:
    """prediction_accuracy の production（horizon=1）の記録と、この道の production を突き合わせる。

    記録の基準の日は、同じ市場の取っておいた日のうちその日以前の最後の取引日に寄せる（#3461）。
    同じ (market, symbol, 寄せた日) が何回も記録されていれば新しい回を使う。参考のみ。
    n_unmatched は取っておいた日に寄せたがその銘柄の行が無い記録、n_outside_window は
    取っておいた日に寄せられない記録の数。
    """
    empty = {
        "n_matched": 0,
        "direction_agreement": None,
        "median_ratio_diff": None,
        "n_unmatched": 0,
        "n_outside_window": 0,
    }
    recorded = load_prediction_accuracy(
        horizon=_HORIZON, limit=0, model_name="production", days=n_days + 5
    )
    if recorded is None or recorded.empty or backtest_production.empty:
        return empty
    if not {"market", "symbol", "predicted_at", "predicted_ratio"}.issubset(recorded.columns):
        return empty

    market_days = {
        str(market): sorted(pd.to_datetime(group["date"]).unique())
        for market, group in backtest_production.groupby("market")
    }
    days: list[Optional[str]] = []
    for predicted_at, market in zip(recorded["predicted_at"], recorded["market"]):
        try:
            base: Optional[str] = _base_bar_date(str(predicted_at), str(market)).strftime(
                "%Y-%m-%d"
            )
        except ValueError:
            base = None
        days.append(_snap_to_trading_day(base, str(market), market_days.get(str(market), [])))
    recorded = recorded.assign(date=days, recorded_ratio=recorded["predicted_ratio"])
    recorded = recorded.dropna(subset=["recorded_ratio"])
    n_outside = int(recorded["date"].isna().sum())
    recorded = recorded.dropna(subset=["date"])
    recorded = recorded.sort_values("predicted_at", ascending=False).drop_duplicates(
        subset=["market", "symbol", "date"], keep="first"
    )
    merged = backtest_production.merge(
        recorded[["market", "symbol", "date", "recorded_ratio"]],
        on=["market", "symbol", "date"],
        how="inner",
    )
    n_unmatched = int(len(recorded) - len(merged))
    logger.info(
        "本番の記録との突き合わせ: matched=%d unmatched=%d outside_window=%d",
        len(merged),
        n_unmatched,
        n_outside,
    )
    if merged.empty:
        empty.update(n_unmatched=n_unmatched, n_outside_window=n_outside)
        return empty
    recorded_ratio = pd.to_numeric(merged["recorded_ratio"], errors="coerce")
    backtest_ratio = merged["predicted_ratio"].astype(float)
    return {
        "n_matched": int(len(merged)),
        "direction_agreement": float(((recorded_ratio >= 0) == (backtest_ratio >= 0)).mean()),
        "median_ratio_diff": float((recorded_ratio - backtest_ratio).median()),
        "n_unmatched": n_unmatched,
        "n_outside_window": n_outside,
    }


def _market_summaries(
    table: pd.DataFrame,
    universe: list[tuple[str, str]],
    market_symbols: dict[str, int],
    market_days: dict[str, set],
    days: list[pd.Timestamp],
    watchlist: Optional[set[str]],
    required_with_rows: set[str],
) -> dict[str, dict]:
    """universe の市場ごとの、行の見込みと、比べられた行の数と物差し。

    行のある銘柄が1つも無い市場も書く（その市場が丸ごと欠けた回を結果から読めるようにする）。
    採点の行の見込みは（その市場で y のある日の数）×（行のある銘柄の数）。日は jp と us を
    合わせたものなので、全部の日 × 全部の銘柄だと休場日の分だけ足りなくなる。
    発注する市場には、取っておいた日のうちの東証の営業日の数と、そのうち行のある日の数も書く。
    表に無い年は平日を全部営業日に数えるので、分母が大きくなる側に倒れる。
    発注する市場にはウォッチリストの銘柄の数と、そのうち行のある銘柄の数も書く。
    watchlist が空か None のときは None を書き、銘柄の線は universe の数で判定する。
    """
    summaries: dict[str, dict] = {}
    for market in sorted({m for m, _ in universe}):
        n_symbols = market_symbols.get(market, 0)
        n_dates = len(market_days.get(market, ()))
        candidate, production = both_metrics(table[table["market"] == market])
        summaries[market] = {
            "n_universe_symbols": sum(1 for m, _ in universe if m == market),
            "n_symbols": n_symbols,
            "n_dates": n_dates,
            "expected_rows": n_dates * n_symbols,
            "n_compared": min(candidate["n_baseline"], production["n_baseline"]),
            "candidate": candidate,
            "production": production,
        }
    if _PATH_CHECK_REQUIRED_MARKET in summaries:
        business_days = {day for day in days if is_jp_business_day(day.date())}
        rows_days = market_days.get(_PATH_CHECK_REQUIRED_MARKET, set())
        summaries[_PATH_CHECK_REQUIRED_MARKET].update(
            n_business_dates=len(business_days),
            n_business_dates_with_rows=len(business_days & rows_days),
            n_watchlist_symbols=len(watchlist) if watchlist else None,
            n_watchlist_symbols_with_rows=(
                len(watchlist & required_with_rows) if watchlist else None
            ),
        )
    return summaries


def evaluate_holdout(
    cutoff_dates: list[pd.Timestamp],
    candidate_models: list[tuple[str, Any]],
    production_models: list[tuple[str, Any]],
    live_predict: Callable[..., Optional[PredictionResult]],
) -> HoldoutEvaluation:
    """取っておいた日について候補と production を比べ、勝ちを判定する。

    Args:
        cutoff_dates: 取っておく日（holdout_dates の結果。先頭が締め日）
        candidate_models: 候補の（重みを引く名前, モデルの実物）。名前は本番の名前にする
        production_models: production の（重みを引く名前, モデルの実物）
        live_predict: 本番の予想の関数（market, symbol, base_price=, on_stale=）。
            道の一致の検査に使う

    Returns:
        HoldoutEvaluation

    Raises:
        ValueError: 日・銘柄・比べられる行が無いとき、重みの名前が本番の名前でないとき
        RuntimeError: 候補の予想が全モデルで失敗した行があるとき（負けでなく失敗にする）
        Exception: 特徴量の読み込みの失敗（DB の例外）
    """
    if not cutoff_dates:
        raise ValueError("取っておく日が無い")
    _check_weight_names(candidate_models, "候補")
    _check_weight_names(production_models, "production")

    days = [pd.Timestamp(d).normalize() for d in cutoff_dates]
    day_set = set(days)
    date_strs = [d.strftime("%Y-%m-%d") for d in days]
    universe = sorted(get_all_symbols())
    if not universe:
        raise ValueError("stock_features に銘柄が無い")
    watchlist = load_watchlist_symbols(_PATH_CHECK_REQUIRED_MARKET)
    if not watchlist:
        logger.warning(
            "ウォッチリストの %s の銘柄が読めないか空なので、universe の銘柄の数で判定する",
            _PATH_CHECK_REQUIRED_MARKET,
        )

    n_cand_models = len(candidate_models)
    n_prod_models = len(production_models)
    degraded = {"candidate": 0, "production": 0}
    skipped = {"no_price": 0, "candidate_none": 0, "production_none": 0, "production_error": 0}
    rows: list[dict] = []
    path_diffs: list[float] = []
    # 取っておいた日に y の埋まった行がある銘柄（上場廃止などで行の無い銘柄は数えない）
    n_symbols = 0
    # 市場ごとの、y の埋まった行がある銘柄の数と日（休場日の違いで日数が市場ごとに違う）
    market_symbols: dict[str, int] = {}
    market_days: dict[str, set] = {}
    # 発注する市場の行のある銘柄（ウォッチリストとの積を銘柄の線の分子にする）
    required_with_rows: set[str] = set()
    # 道の一致の検査は市場ごとに分けて取る（market, symbol の順だと jp だけになる）
    path_quotas = _path_check_quotas(universe)
    path_compared: dict[str, int] = {market: 0 for market in path_quotas}
    path_skipped: dict[str, int] = {reason: 0 for reason in _PATH_SKIP_REASONS}
    cand_weights = _WeightsRecorder()
    prod_weights = _WeightsRecorder()

    for market, symbol in universe:
        df = load_stock_features(market, symbol, raise_on_error=True)
        if df is None or df.empty or "date" not in df.columns or "y" not in df.columns:
            continue
        # 読めない銘柄は no_price に倒さず、特徴量と同じく評価を例外にする（#2411）
        closes = close_by_day(
            load_raw_ohlcv(market, symbol, start_date=days[0], raise_on_error=True)
        )
        row_days = pd.to_datetime(df["date"], errors="coerce").dt.normalize()

        # 同じ日の行が重なっていれば後ろの行を使う
        positions = {
            pd.Timestamp(d): i for i, d in enumerate(row_days) if pd.notna(d) and d in day_set
        }
        target_positions = [
            (day, pos) for day, pos in sorted(positions.items()) if pd.notna(df["y"].iloc[pos])
        ]
        if not target_positions:
            continue
        n_symbols += 1
        market_symbols[market] = market_symbols.get(market, 0) + 1
        market_days.setdefault(market, set()).update(day for day, _ in target_positions)
        if market == _PATH_CHECK_REQUIRED_MARKET:
            required_with_rows.add(str(symbol).upper())
        for day, pos in target_positions:
            actual = df["y"].iloc[pos]
            price = closes.get(day)
            if price is None:
                skipped["no_price"] += 1
                continue
            latest_X = feature_row(df, pos, market)
            cand = ensemble_diff_ratio(
                latest_X,
                price,
                market,
                symbol,
                _HORIZON,
                candidate_models,
                weights_fn=cand_weights,
            )
            # 欠けは予想した行ごとに数える（相手側で飛ばす行でも、候補の欠けは勝ちを止める）
            if cand is not None and cand.model_count < n_cand_models:
                degraded["candidate"] += 1
            prod, prod_failed = _production_outcome(
                latest_X, price, market, symbol, production_models, prod_weights
            )
            if prod is not None and prod.model_count < n_prod_models:
                degraded["production"] += 1
            if prod_failed:
                skipped["production_error"] += 1
                continue
            if cand is None:
                skipped["candidate_none"] += 1
                continue
            if prod is None:
                skipped["production_none"] += 1
                continue
            rows.append(
                {
                    "market": market,
                    "symbol": symbol,
                    "date": day.strftime("%Y-%m-%d"),
                    "actual_ratio": float(actual),
                    "candidate_ratio": cand.diff_ratio,
                    "production_ratio": prod.diff_ratio,
                }
            )

        # 市場ごとに、比べられた銘柄が割り当ての数になるまで（symbol の順に）道の一致を確かめる。
        # 飛ばした銘柄は割り当てを使わないので、先頭の銘柄が飛んでも次の銘柄へ進む
        if path_compared[market] < path_quotas[market]:
            diff, skip_reason = _path_diff(
                df, closes.get(row_days.iloc[-1]), market, symbol, production_models, live_predict
            )
            if diff is not None:
                path_diffs.append(diff)
                path_compared[market] += 1
            elif skip_reason is not None:
                path_skipped[skip_reason] += 1

    if not rows:
        raise ValueError("候補と production の予想がそろった行が無い")

    table = pd.DataFrame(rows)
    candidate, production = both_metrics(with_market_day(table))
    daily = daily_metrics(table, date_strs)

    max_abs_diff = max(path_diffs) if path_diffs else None
    required_compared = path_compared.get(_PATH_CHECK_REQUIRED_MARKET, 0) > 0
    path_check = {
        "compared": len(path_diffs),
        "max_abs_diff": max_abs_diff,
        "passed": required_compared and max_abs_diff is not None and max_abs_diff <= PATH_CHECK_TOL,
        "compared_by_market": path_compared,
        "skipped_by_reason": path_skipped,
    }

    markets = _market_summaries(
        table, universe, market_symbols, market_days, days, watchlist, required_with_rows
    )
    expected_rows = sum(m["expected_rows"] for m in markets.values())

    # 票は jp の銘柄が線に届いた日だけで数える（#1714）。日ごとの物差しは全市場の行のまま。
    # 票に数える日のうち物差しの無い日は勝ちに数えず、日数には入れる
    need_symbols = vote_need_symbols(
        markets.get(_PATH_CHECK_REQUIRED_MARKET, {}).get("n_universe_symbols", 0), watchlist
    )
    vote_dates, vote_skipped = split_vote_days(table, date_strs, need_symbols, watchlist)
    vote_set = set(vote_dates)
    daily_diff = [
        0.0 if d["diff"] is None else float(d["diff"]) for d in daily if d["date"] in vote_set
    ]
    decision = judge_win(candidate, production, daily_diff, expected_rows)
    reasons = list(decision.reasons)
    if degraded["candidate"]:
        reasons.append(_DEGRADED_CANDIDATE.format(n=degraded["candidate"]))
    if not path_diffs:
        reasons.append(_PATH_CHECK_NOTHING)
    else:
        if not required_compared:
            reasons.append(_PATH_CHECK_NO_JP)
        if max_abs_diff is not None and max_abs_diff > PATH_CHECK_TOL:
            reasons.append(_PATH_CHECK_FAILED)
    required_shortfalls = required_market_reasons(markets)
    reasons.extend(required_shortfalls)
    # 定数の予想は全市場に加えて jp の中でも確かめる（#1718）
    required_constant = required_market_constant_reason(markets)
    if required_constant is not None:
        reasons.append(required_constant)
    decision = WinDecision(won=not reasons, reasons=reasons)

    reference = _recorded_reference(
        table[["market", "symbol", "date", "production_ratio"]].rename(
            columns={"production_ratio": "predicted_ratio"}
        ),
        len(days),
    )

    return HoldoutEvaluation(
        cutoff=date_strs[0],
        dates=date_strs,
        n_symbols=n_symbols,
        expected_rows=expected_rows,
        markets=markets,
        candidate=candidate,
        production=production,
        daily=daily,
        path_check=path_check,
        recorded_reference=reference,
        decision=decision,
        degraded_rows=degraded,
        skipped_rows=skipped,
        weights={"candidate": cand_weights.summary(), "production": prod_weights.summary()},
        required_market_shortfalls=required_shortfalls,
        vote_dates=vote_dates,
        vote_skipped=vote_skipped,
        vote_need_symbols=need_symbols,
    )


def _path_diff(
    df: pd.DataFrame,
    base_price: Optional[float],
    market: str,
    symbol: str,
    production_models: list,
    live_predict: Callable[..., Optional[PredictionResult]],
) -> tuple[Optional[float], Optional[str]]:
    """最後の行について、この道の production と本番の予想の diff_ratio の差の絶対値を出す。

    基準の値段は market_data_raw の最後の行の日の終値を本番の予想へ渡す。yfinance の最後の足は
    22:00 JST には特徴量の最後の行より新しいことがあり、それだと比べられない（#1675）。
    値段の出どころの違いを道の違いと取り違えないよう、この道にも本番の予想の基準の値段
    （current_price）を渡す。

    Args:
        df: その銘柄の特徴量
        base_price: 最後の行の日の終値。無ければ比べない

    Returns:
        (差の絶対値, None)。比べられなければ (None, 飛ばした理由)
    """
    if base_price is None:
        return None, _PATH_SKIP_NO_BASE_PRICE
    stale: list[str] = []
    live = live_predict(
        market, symbol, base_price=base_price, on_stale=lambda _m, s: stale.append(s)
    )
    if live is None:
        return None, _PATH_SKIP_STALE if stale else _PATH_SKIP_LIVE_NONE
    outcome, failed = _production_outcome(
        feature_row(df, -1, market),
        float(live.current_price),
        market,
        symbol,
        production_models,
        weights_fn=load_model_weights,
    )
    if failed or outcome is None:
        return None, _PATH_SKIP_PRODUCTION_NONE
    return abs(float(live.diff_ratio) - outcome.diff_ratio), None
