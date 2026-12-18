"""drift_record の記録を組む関数を直に呼んで、分かれ道を固める（#3582）。

今まではジョブ（run_daily_drift_check）を差し替えで回す間接のテストだけだった。
"""

import logging
import math
from datetime import datetime, timedelta, timezone

from src.orchestration.jobs.drift_record import (
    BELOW_MIN_SAMPLES,
    BELOW_MIN_SAMPLES_AFTER_BOUNDARY,
    FRESH_SKIPPED,
    NO_ROWS_AFTER_BOUNDARY,
    OVER_CAP,
    RETRAIN_FAILED,
    RETRAINED,
    DriftNotEvaluated,
    build_not_evaluated,
    build_skipped_day_record,
    build_triggered_symbols,
)

_MAE = 0.05
_HIT = 0.45


def _row(symbol: str, mae: float | None, hit: float | None, market: str = "jp") -> dict:
    return {
        "market": market,
        "symbol": symbol,
        "mean_abs_error": mae,
        "direction_accuracy": hit,
    }


def _key(symbol: str, market: str = "jp") -> dict:
    return {"market": market, "symbol": symbol}


def _by_symbol(result):
    assert result is not None
    return {t.symbol: t for t in result}


def test_lines_none_compares_with_base_threshold():
    """線の写像が None なら、全銘柄を基の hit_rate_threshold と比べる。"""
    result = build_triggered_symbols(
        [_row("A", 0.01, 0.40), _row("B", 0.01, 0.50)], [], [], [], _MAE, _HIT, None
    )
    got = _by_symbol(result)
    assert got["A"].hit_rate_over is True
    assert got["B"].hit_rate_over is False


def test_symbol_missing_from_lines_falls_back_to_base():
    """写像にある銘柄はその線、無い銘柄は基の線と比べる（#3538）。"""
    lines = {("jp", "A"): 0.35}
    result = build_triggered_symbols(
        [_row("A", 0.01, 0.40), _row("B", 0.01, 0.40)], [], [], [], _MAE, _HIT, lines
    )
    got = _by_symbol(result)
    # A は広げた線 0.35 より上なので超えない、B は基の線 0.45 以下なので超える
    assert got["A"].hit_rate_over is False
    assert got["B"].hit_rate_over is True


def test_values_equal_to_lines_count_as_over():
    """線と等しい値は超えたと数える（MAE は >=、Hit Rate は <=）。"""
    lines = {("jp", "A"): 0.30}
    result = build_triggered_symbols(
        [_row("A", _MAE, 0.30), _row("B", _MAE, _HIT)], [], [], [], _MAE, _HIT, lines
    )
    got = _by_symbol(result)
    for symbol in ("A", "B"):
        assert got[symbol].mae_over is True
        assert got[symbol].hit_rate_over is True


def test_disposition_later_wins_and_rest_over_cap():
    """扱いは fresh_skipped → targets → retrained の順に書き、後が勝つ。どれにも無ければ over_cap。"""
    ranked = [_row(s, 0.10, 0.30) for s in ("F", "T", "R", "X", "FR")]
    result = build_triggered_symbols(
        ranked,
        fresh_skipped=[_key("F"), _key("FR")],
        targets=[_key("T"), _key("R"), _key("FR")],
        retrained=[_key("R"), _key("FR")],
        mae_threshold=_MAE,
        hit_rate_threshold=_HIT,
    )
    got = _by_symbol(result)
    assert got["F"].disposition == FRESH_SKIPPED
    assert got["T"].disposition == RETRAIN_FAILED
    assert got["R"].disposition == RETRAINED
    assert got["FR"].disposition == RETRAINED
    assert got["X"].disposition == OVER_CAP


def test_disposition_keyed_by_market_and_symbol():
    """扱いは (market, symbol) で引く。市場が違えば別の銘柄である。"""
    result = build_triggered_symbols(
        [_row("A", 0.10, 0.30, market="us")], [], [], [_key("A", market="jp")], _MAE, _HIT
    )
    assert result is not None
    assert result[0].disposition == OVER_CAP


def test_nan_values_become_none_and_flags_false():
    """NaN の値は None で書き、比べた印は偽になる。"""
    result = build_triggered_symbols(
        [_row("A", math.nan, math.nan)], [], [], [], _MAE, _HIT, {("jp", "A"): 0.40}
    )
    got = _by_symbol(result)["A"]
    assert got.mean_abs_error is None
    assert got.direction_accuracy is None
    assert got.mae_over is False
    assert got.hit_rate_over is False


def test_values_are_floats_and_order_follows_ranked():
    """値は float にし、並びは ranked のまま。"""
    result = build_triggered_symbols(
        [_row("B", 1, 0, market="us"), _row("A", 0.06, 0.4)], [], [], [], _MAE, _HIT
    )
    assert result is not None
    assert [(t.market, t.symbol) for t in result] == [("us", "B"), ("jp", "A")]
    assert isinstance(result[0].mean_abs_error, float)
    assert isinstance(result[0].direction_accuracy, float)
    assert (result[0].mean_abs_error, result[0].direction_accuracy) == (1.0, 0.0)


def test_empty_ranked_returns_empty_list():
    """超えた銘柄が無ければ空の一覧（None ではない）。"""
    assert build_triggered_symbols([], [_key("A")], [], [], _MAE, _HIT) == []


def test_missing_key_returns_none_and_logs_error(caplog):
    """ranked の行に鍵が欠けると、例外を出さず None を返し ERROR を残す。"""
    caplog.set_level(logging.ERROR)
    broken = {"market": "jp", "symbol": "A", "mean_abs_error": 0.1}
    assert build_triggered_symbols([broken], [], [], [], _MAE, _HIT) is None
    assert any(r.levelname == "ERROR" and "一覧" in r.getMessage() for r in caplog.records)


def test_missing_key_in_disposition_list_returns_none(caplog):
    """扱いの一覧の行に鍵が欠けても None を返す。"""
    caplog.set_level(logging.ERROR)
    assert build_triggered_symbols([], [{"market": "jp"}], [], [], _MAE, _HIT) is None
    assert any(r.levelname == "ERROR" for r in caplog.records)


def test_not_evaluated_without_boundary():
    """境が None なら below_min_samples で、production_changed_at は None。"""
    got = build_not_evaluated(3, 20, None)
    assert got == DriftNotEvaluated(BELOW_MIN_SAMPLES, 3, 20, None)


def test_not_evaluated_with_boundary_writes_utc_iso():
    """境があれば below_min_samples_after_boundary で、境は UTC の ISO の文字。"""
    jst = timezone(timedelta(hours=9))
    changed_at = datetime(2026, 12, 18, 9, 30, 15, 123456, tzinfo=jst)
    got = build_not_evaluated(3.0, 20.0, changed_at)  # type: ignore[arg-type]
    assert got.reason == BELOW_MIN_SAMPLES_AFTER_BOUNDARY
    assert got.production_changed_at == "2026-12-18T00:30:15+00:00"
    assert isinstance(got.n_below_min_samples, int)
    assert isinstance(got.min_samples, int)
    assert (got.n_below_min_samples, got.min_samples) == (3, 20)


def test_skipped_day_record_values():
    """判定に入る前に銘柄が残らなかった日は、0件・warn 偽・空の一覧と理由を書く。"""
    changed_at = datetime(2026, 12, 17, 6, 0, tzinfo=timezone.utc)
    record = build_skipped_day_record(NO_ROWS_AFTER_BOUNDARY, changed_at, 20, 0.3, 0.05, 0.45)
    assert (record.n_evaluated, record.n_triggered, record.triggered_share) == (0, 0, 0.0)
    assert record.warn is False
    assert record.triggered_symbols == []
    assert (record.warn_share, record.mae_threshold, record.hit_rate_threshold) == (
        0.3,
        0.05,
        0.45,
    )
    assert (record.fresh_skipped, record.retrain_targets, record.retrain_success) == (0, 0, 0)
    assert record.retrain_seconds is None
    assert record.not_evaluated == DriftNotEvaluated(
        NO_ROWS_AFTER_BOUNDARY, 0, 20, "2026-12-17T06:00:00+00:00"
    )


def test_skipped_day_record_without_boundary():
    """境が None なら not_evaluated の境も None。"""
    record = build_skipped_day_record("no_rows", None, 20, 0.3, 0.05, 0.45)
    assert record.not_evaluated is not None
    assert record.not_evaluated.reason == "no_rows"
    assert record.not_evaluated.production_changed_at is None
