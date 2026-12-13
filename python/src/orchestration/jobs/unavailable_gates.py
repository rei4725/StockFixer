"""ジョブの「取れなかった銘柄・失敗した銘柄が多すぎる」判定。

daily.py からの責務分離（ファイル行数ガード対策）。
"""

import logging
from collections import Counter
from typing import TYPE_CHECKING, Any, Optional

from src.market_data.batch_db_write import has_price_step
from src.orchestration.job_errors import NonRetryableJobError
from src.orchestration.jobs.common import _notify_stage_failure
from src.orchestration.jobs.fetch_record import record_fetch
from src.prediction.predict_unified import (
    BASE_PRICE_DATE_MISMATCH,
    BasePriceSkip,
    base_price_skips,
)
from src.utils.logger import get_logger

if TYPE_CHECKING:
    from src.domain.types import BatchResult
    from src.rule_engine.types import RuleSignalBatch

logger = get_logger(__name__)

# 取得のエラーと段差の足の知らせに並べる銘柄の上限（#1256・#1643）
_FETCH_ERROR_NOTICE_SYMBOL_LIMIT = 5

# 止まった相場の指標の知らせに並べる「列と最後の日」の組の上限（#1634）。[1/6] の知らせは
# Discord の欄に入るので長くしない。ふつうは止まった列ごとに1組で、列は6つである
_MACRO_STALE_NOTICE_GROUP_LIMIT = 6

# 基準の値段の知らせに並べる「足の日と特徴量の日」の組の上限（#1662）。[3/6] の知らせも
# Discord の欄に入るので長くしない
_BASE_PRICE_DATE_NOTICE_GROUP_LIMIT = 3

# 8:50 の自動発注が注文を出す市場（#1432）
_ORDER_MARKET = "jp"


def _raise_if_fetch_mostly_unavailable(
    total: int,
    batch_result: "BatchResult",
    market_totals: Optional[dict[str, int]] = None,
) -> None:
    """取得のスキップ+エラーが対象の線を超えたら RuntimeError を投げる（#811）。

    run_batch_pipeline は銘柄ごとのスキップ・エラーを例外にしないため、全銘柄が
    スキップされても [1/6] が「完了」になり、古い特徴量で予測を保存し続けた。
    全体の割合に加えて、8:50 が発注する市場（jp）の銘柄だけの割合も同じ線で見る。
    jp は全体の約3割のため、jp が大きく欠けても全体の線に届かない（#1432）。
    線の下でも取得のエラーが1件以上あれば、件数と先頭の銘柄を1回知らせる（#1256）。
    毎日あるスキップ（足の止まった銘柄）は知らせに数えない。
    相場の指標の列が止まった・欠けた銘柄は、線の上なら止める文に原因を足し、線の下なら1回知らせる
    （#1634・#1642）。
    段差の足で外した銘柄は、線の下でも1件以上あれば1回知らせる（#1643）。
    線の判定の前に、その日の取得の数を results/data_fetch に書く。線を超えて止まる日も残す（#2478）。
    """
    from config.settings import DAILY_FETCH_MAX_UNAVAILABLE_RATIO

    record_fetch(total, batch_result, market_totals)
    if total <= 0:
        return
    unavailable = len(batch_result.skipped) + len(batch_result.failed)
    if unavailable / total > DAILY_FETCH_MAX_UNAVAILABLE_RATIO:
        raise RuntimeError(
            f"取得できなかった銘柄が多すぎる: スキップ {len(batch_result.skipped)}"
            f" + エラー {len(batch_result.failed)} / 対象 {total}"
            f"（線 {DAILY_FETCH_MAX_UNAVAILABLE_RATIO:.0%}）{_macro_skip_cause(batch_result)}"
        )
    _raise_if_order_market_mostly_unavailable(market_totals or {}, batch_result)
    _notify_fetch_errors(total, batch_result)
    _notify_macro_skips(total, batch_result)
    _notify_price_step_skips(total, batch_result)
    _notify_stale_bar_lags(total, batch_result)


def _raise_if_order_market_mostly_unavailable(
    market_totals: dict[str, int], batch_result: "BatchResult"
) -> None:
    """発注する市場の銘柄だけのスキップ+エラーが線を超えたら RuntimeError を投げる（#1432）。

    一部の jp 銘柄の予想だけで 8:50 の新規が出て、予想の無い保有の売りが欠けるのを止める。
    """
    from config.settings import DAILY_FETCH_MAX_UNAVAILABLE_RATIO

    market = _ORDER_MARKET
    market_total = market_totals.get(market, 0)
    if market_total <= 0:
        return
    n_skipped = sum(1 for s in batch_result.skipped if _skipped_market(s) == market)
    n_failed = sum(1 for f in batch_result.failed if f.market == market)
    if (n_skipped + n_failed) / market_total > DAILY_FETCH_MAX_UNAVAILABLE_RATIO:
        raise RuntimeError(
            f"{market} の取得できなかった銘柄が多すぎる: スキップ {n_skipped}"
            f" + エラー {n_failed} / {market} の対象 {market_total}"
            f"（線 {DAILY_FETCH_MAX_UNAVAILABLE_RATIO:.0%}）{_macro_skip_cause(batch_result)}"
        )


def order_market_predictions_mostly_missing(
    market_totals: dict[str, int], output_rows: list
) -> bool:
    """発注する市場の対象のうち予想の出なかった割合が線を超えたら知らせて True を返す（#1438）。

    [3/6] は基準の値段が取れない銘柄などを黙って飛ばすため、[1/6] の線の後でも jp の
    予想が大きく欠けうる。呼び出し元は True のとき保存の印を立てず、8:50 の新規を止める。
    線の下でも基準の値段で飛ばした jp の銘柄があれば、回に1通にまとめて知らせる（#1662）。
    """
    gap = _order_market_prediction_gap(market_totals, output_rows)
    if gap is None:
        _notify_base_price_skips(market_totals)
        return False
    message = f"{gap}。予想は保存したが、今日の新規は止める"
    logger.warning("[3/6] 予測 (production): %s", message)
    _notify_stage_failure(
        f"[3/6] 予測 (production) の {_ORDER_MARKET} の欠け", RuntimeError(message)
    )
    return True


def _skipped_market(skipped: object) -> Optional[str]:
    """スキップの結果（market の鍵を持つ dict）から市場を返す。"""
    if isinstance(skipped, dict):
        return skipped.get("market")
    return getattr(skipped, "market", None)


def _head_symbols(names: list[str]) -> str:
    """知らせに載せる先頭の銘柄の文を返す。上限より多ければ「ほか」を足す。"""
    head = ", ".join(names[:_FETCH_ERROR_NOTICE_SYMBOL_LIMIT])
    if len(names) > _FETCH_ERROR_NOTICE_SYMBOL_LIMIT:
        head += " ほか"
    return head


def _notify_fetch_errors(total: int, batch_result: "BatchResult") -> None:
    """取得のエラーが1件以上なら、件数と先頭の銘柄（市場つき）を知らせる（#1256）。

    取れなかった銘柄は予想・採点・保有の売りの材料が前の日のままになるため、
    後の段は止めずに、手で取り直せるようその日のうちに知らせる。
    """
    if not batch_result.failed:
        return
    names = [f"{f.market}_{f.symbol}" for f in batch_result.failed]
    message = f"取得のエラーが {len(names)} 件あった（対象 {total}）: {_head_symbols(names)}"
    logger.warning("[1/6] データ取得: %s", message)
    _notify_stage_failure("[1/6] データ取得の一部の銘柄", RuntimeError(message))


def _macro_stale_summary(batch_result: "BatchResult") -> str:
    """止まった列と最後の日と銘柄の数の文を返す。止まった銘柄が無ければ空（#1634）。"""
    skips = batch_result.macro_stale
    groups = Counter((col, day) for skip in skips for col, day in skip.columns.items())
    if not groups:
        return ""
    limit = _MACRO_STALE_NOTICE_GROUP_LIMIT
    ranked = sorted(groups.items(), key=lambda item: (-item[1], item[0]))
    parts = [f"{col}（最後の日 {day}、{n} 件）" for (col, day), n in ranked[:limit]]
    more = " ほか" if len(ranked) > limit else ""
    return (
        f"相場の指標の列が止まって特徴量を作らなかった銘柄 {len(skips)} 件: "
        f"{', '.join(parts)}{more}"
    )


def _macro_missing_summary(batch_result: "BatchResult") -> str:
    """欠けた列と銘柄の数の文を返す。欠けた銘柄が無ければ空（#1642）。

    欠けた列は決まった6列の中なので、止まった列の組と違って上限で切らない。
    """
    skips = batch_result.macro_missing
    groups = Counter(col for skip in skips for col in skip.columns)
    if not groups:
        return ""
    ranked = sorted(groups.items(), key=lambda item: (-item[1], item[0]))
    parts = [f"{col}（欠けた、{n} 件）" for col, n in ranked]
    return f"相場の指標の列が欠けて特徴量を作らなかった銘柄 {len(skips)} 件: {', '.join(parts)}"


def _macro_skip_summary(batch_result: "BatchResult") -> str:
    """止まった列と欠けた列の文をつないで返す。どちらも無ければ空（#1634・#1642）。"""
    summaries = (_macro_stale_summary(batch_result), _macro_missing_summary(batch_result))
    return "。".join(summary for summary in summaries if summary)


def _macro_skip_cause(batch_result: "BatchResult") -> str:
    """線を超えた文の後ろに足す、原因の列の文を返す。止まった・欠けた銘柄が無ければ空。"""
    summary = _macro_skip_summary(batch_result)
    return f"。{summary}" if summary else ""


def _notify_macro_skips(total: int, batch_result: "BatchResult") -> None:
    """線の下でも列が止まった・欠けた銘柄があれば、回に1通にまとめて知らせる（#1634・#1642）。

    銘柄ごとの WARNING のログにしか出ないと、古い指標で銘柄が予想から落ちた朝に
    ログを読むまで原因が分からない。
    """
    summary = _macro_skip_summary(batch_result)
    if not summary:
        return
    message = f"{summary}（対象 {total}）"
    logger.warning("[1/6] データ取得: %s", message)
    _notify_stage_failure("[1/6] データ取得の相場の指標", RuntimeError(message))


def _notify_price_step_skips(total: int, batch_result: "BatchResult") -> None:
    """段差の足で外した銘柄が1件以上なら、件数と先頭の銘柄（市場つき）を知らせる（#1643）。

    段差の銘柄は予想・学習・新規の候補から外れて stock_features も消えるが、銘柄ごとの
    WARNING のログと読み手の無い data_quality_log にしか残らず、数日気づかなかった（#1492）。
    毎日あるスキップ（足の止まった銘柄）と違って品質の結果を持つので、それで見分ける。
    並びは取得の終わった順によらないよう、市場と銘柄の順にする。
    """
    names = sorted(
        f"{s['market']}_{s['symbol']}"
        for s in batch_result.skipped
        if isinstance(s, dict) and has_price_step(s.get("quality_result"))
    )
    if not names:
        return
    message = (
        f"全期間を取り直しても段差の足が残り、予想と学習から外した銘柄が {len(names)} 件あった"
        f"（対象 {total}）: {_head_symbols(names)}"
    )
    logger.warning("[1/6] データ取得: %s", message)
    _notify_stage_failure("[1/6] データ取得の段差の足", RuntimeError(message))


def _notify_stale_bar_lags(total: int, batch_result: "BatchResult") -> None:
    """東証の営業日の足が欠けた jp の銘柄が1件以上なら、回に1通にまとめて知らせる（#2320）。

    差分の足が空の銘柄は線の内なら前の足のまま特徴量を作り、成功に数えられるので、
    スキップ+エラーの線にも取得のエラーの知らせにも入らない。前の営業日の足のままの予想で
    8:50 の新規と売りが出る前に気づけるようにする。並びは市場と銘柄の順にする。
    控えには us も入る（#3027）が、8:50 の発注は jp だけなので知らせは jp の控えに絞る。
    """
    lags = sorted(
        (lag for lag in batch_result.stale_bar_lags if lag.market == _ORDER_MARKET),
        key=lambda lag: (lag.market, lag.symbol),
    )
    if not lags:
        return
    names = [
        f"{lag.market}_{lag.symbol}（最新の足 {lag.last_bar}、{lag.days}営業日）" for lag in lags
    ]
    message = (
        f"差分の足が空で東証の営業日の足が欠け、前の足のまま特徴量を作った銘柄が {len(lags)} 件あった"
        f"（対象 {total}）: {_head_symbols(names)}"
    )
    logger.warning("[1/6] データ取得: %s", message)
    _notify_stage_failure(
        f"[1/6] データ取得の {_ORDER_MARKET} の営業日の足の欠け", RuntimeError(message)
    )


def _rule_signals_mostly_unavailable(batch: "RuleSignalBatch") -> bool:
    """シグナルを出せなかった銘柄が対象の線を超えたかを返す（#822・#1191）。

    線は日次の取得（#811）と同じ DAILY_FETCH_MAX_UNAVAILABLE_RATIO を使う。
    """
    from config.settings import DAILY_FETCH_MAX_UNAVAILABLE_RATIO

    if batch.total <= 0:
        return False
    return len(batch.unavailable) / batch.total > DAILY_FETCH_MAX_UNAVAILABLE_RATIO


def _rule_unavailable_cause(batch: "RuleSignalBatch") -> str:
    """線を超えた文の後ろに足す、理由ごとの件数の文を返す。多い順、同数は理由の名前の順（#2173）。"""
    groups = Counter(u.reason for u in batch.unavailable)
    ranked = sorted(groups.items(), key=lambda item: (-item[1], item[0]))
    parts = [f"{reason} {n} 件" for reason, n in ranked]
    return f"。理由: {', '.join(parts)}" if parts else ""


def _raise_if_rule_signals_mostly_unavailable(batch: "RuleSignalBatch") -> None:
    """シグナルを出せなかった銘柄が対象の線を超えたら RuntimeError を投げる（#822）。

    データが取れない日に保有銘柄の SELL が出ないまま「完了」と記録されるのを止める。
    呼び出し元は、取れた銘柄の保有の SELL を出した後に呼ぶ（#1191）。
    """
    from config.settings import DAILY_FETCH_MAX_UNAVAILABLE_RATIO

    unavailable = len(batch.unavailable)
    if _rule_signals_mostly_unavailable(batch):
        raise RuntimeError(
            f"ルールシグナルを出せなかった銘柄が多すぎる: {unavailable} / 対象 {batch.total}"
            f"（線 {DAILY_FETCH_MAX_UNAVAILABLE_RATIO:.0%}）{_rule_unavailable_cause(batch)}"
        )


def _count_optimization_failed(results: list[dict[str, Any]]) -> int:
    """最適化の結果のうち、success でも skipped でもない行の数を返す（#973）。"""
    return sum(1 for r in results if r.get("status") not in ("success", "skipped"))


def raise_if_optimization_mostly_failed(results: list[dict[str, Any]]) -> None:
    """週の最適化の結果が空か、失敗が線を超えたら NonRetryableJobError を投げる（#1581）。

    銘柄ごとの失敗は例外にならないため、大半の銘柄が失敗した週も success と記録され、
    同じ週の補完が止まり、発注が古い閾値と SL/TP のまま動いた。分母は結果の件数で、
    skipped（その週に済んだ銘柄）も分母に残す。全体の割合に加えて、8:50 が発注する市場（jp）の
    銘柄だけの割合も同じ線で見る。jp は全体の約3割のため、jp の全部が失敗しても全体の線に
    届かない（#1680）。呼び出し元は完了の知らせの後に呼ぶ。知らせは済んでいるのでやり直さず、
    同じ週の補完に任せる。線は日次の取得（#811）と同じ。
    """
    from config.settings import DAILY_FETCH_MAX_UNAVAILABLE_RATIO

    total = len(results)
    if total <= 0:
        raise NonRetryableJobError("週次バックテスト最適化の結果が空だった")
    failed = _count_optimization_failed(results)
    if failed / total > DAILY_FETCH_MAX_UNAVAILABLE_RATIO:
        raise NonRetryableJobError(
            f"週次バックテスト最適化で失敗した銘柄が多すぎる: {failed} / 結果 {total}"
            f"（線 {DAILY_FETCH_MAX_UNAVAILABLE_RATIO:.0%}）"
        )
    _raise_if_order_market_optimization_mostly_failed(results)


def _raise_if_order_market_optimization_mostly_failed(results: list[dict[str, Any]]) -> None:
    """発注する市場の銘柄だけの失敗が線を超えたら NonRetryableJobError を投げる（#1680）。

    jp の結果が0件の週は見ない。取得と予想の線と同じで、同じ対象で補完しても jp の結果は出ない。
    全部 skipped の週は、全体の線と同じく skipped を分母に残し、失敗0件として通す。
    """
    from config.settings import DAILY_FETCH_MAX_UNAVAILABLE_RATIO

    market = _ORDER_MARKET
    market_results = [r for r in results if r.get("market") == market]
    market_total = len(market_results)
    if market_total <= 0:
        return
    market_failed = _count_optimization_failed(market_results)
    if market_failed / market_total > DAILY_FETCH_MAX_UNAVAILABLE_RATIO:
        raise NonRetryableJobError(
            f"週次バックテスト最適化で {market} の失敗した銘柄が多すぎる: "
            f"{market_failed} / {market} の結果 {market_total}"
            f"（線 {DAILY_FETCH_MAX_UNAVAILABLE_RATIO:.0%}）"
        )


def _raise_if_no_effective_rules(batch: "RuleSignalBatch") -> None:
    """対象が0銘柄の日に NonRetryableJobError を投げる（#1571）。

    有効ルールの表が空の日は保有の SELL が1件も判定されないのに、取れなかった銘柄も
    注文の失敗も0件のため成功で終わる。呼び出し元は記録と知らせの後に呼ぶ。同じ回の中で
    やり直しても表は空のままで同じ知らせが重なるだけなので、リトライはさせない。
    間を空けた同じ日の補完は1回動くので、表が空のままなら知らせは1通増える（#1676）。
    """
    if batch.total > 0:
        return
    message = "有効ルールが0銘柄のため、保有の SELL も含めて判定できなかった"
    logger.error("日次ルールシグナル: %s", message)
    raise NonRetryableJobError(message)


def raise_rule_signal_failures_after_notify(
    batch: "RuleSignalBatch",
    trade_stats: dict[str, Any],
    mostly_unavailable: bool,
    log: logging.Logger,
) -> None:
    """日次ルールシグナルの知らせの後に、ジョブの失敗を投げる（daily.py から移した）。

    ログは呼び手の logger（log）で出す。投げる順は buy_step_error、線を超えた日、
    注文の失敗、有効なルールなしである。
    """
    # 注文の失敗は知らせを送った後にジョブの失敗にする（#1075）。run_scheduler の
    # daily_rule_signals は max_retries: 0 のため、同じ回の中では呼び直されない。
    # 間を空けた同じ日の補完は1回動き、出した約定待ちを飛ばして落ちた注文だけ出す（#1676）。
    errors = trade_stats.get("errors", 0)
    if errors > 0:
        log.error("日次ルールシグナルで注文の失敗が %d 件あった", errors)
    if trade_stats.get("buy_step_error") is not None:  # 新規買いの判定の手順の失敗（#3122）
        raise trade_stats["buy_step_error"]
    if mostly_unavailable:
        _raise_rule_signals_mostly_unavailable_after_notify(batch, errors, log)
    if errors > 0:
        raise RuntimeError(f"日次ルールシグナルで注文の失敗が {errors} 件あった")
    _raise_if_no_effective_rules(batch)


def _raise_rule_signals_mostly_unavailable_after_notify(
    batch: "RuleSignalBatch", errors: int, log: logging.Logger
) -> None:
    """線を超えた日のジョブの失敗を投げる。注文の失敗もあれば、その件数を文に足す（#3107）。"""
    try:
        _raise_if_rule_signals_mostly_unavailable(batch)
    except RuntimeError as e:
        message = str(e)
        if errors > 0:
            message = f"{message}。日次ルールシグナルで注文の失敗が {errors} 件あった"
        log.error("日次ルールシグナル失敗: %s", message)
        raise RuntimeError(message) from e


def _order_market_prediction_gap(market_totals: dict[str, int], output_rows: list) -> Optional[str]:
    """発注する市場の予想の欠けが線を超えていれば件数の文を返す。線の内なら None（#1438）。"""
    from config.settings import DAILY_FETCH_MAX_UNAVAILABLE_RATIO

    market = _ORDER_MARKET
    market_total = market_totals.get(market, 0)
    if market_total <= 0:
        return None
    n_predicted = sum(1 for r in output_rows if getattr(r, "market", None) == market)
    n_missing = max(market_total - n_predicted, 0)
    if n_missing / market_total <= DAILY_FETCH_MAX_UNAVAILABLE_RATIO:
        return None
    return (
        f"{market} の予想の出なかった銘柄が多すぎる: {n_missing} / {market} の対象 {market_total}"
        f"（線 {DAILY_FETCH_MAX_UNAVAILABLE_RATIO:.0%}）{_base_price_skip_cause(market)}"
    )


def _base_price_date_detail(skips: list[BasePriceSkip]) -> str:
    """足の日付の不一致の、足の日と特徴量の日の組と件数の括弧書きを返す（#1662）。"""
    groups = Counter(
        (skip.bar_day, skip.feature_day)
        for skip in skips
        if skip.reason == BASE_PRICE_DATE_MISMATCH
    )
    limit = _BASE_PRICE_DATE_NOTICE_GROUP_LIMIT
    ranked = sorted(groups.items(), key=lambda item: (-item[1], item[0]))
    parts = [
        f"足の日 {bar}・特徴量の日 {feature} が {n} 件" for (bar, feature), n in ranked[:limit]
    ]
    more = " ほか" if len(ranked) > limit else ""
    return f"（{', '.join(parts)}{more}）"


def _base_price_skip_summary(market: str) -> str:
    """基準の値段で飛ばした銘柄の理由ごとの件数の文を返す。飛ばしが無ければ空（#1662）。"""
    skips = [skip for skip in base_price_skips() if skip.market == market]
    if not skips:
        return ""
    ranked = sorted(Counter(skip.reason for skip in skips).items(), key=lambda i: (-i[1], i[0]))
    parts = [
        f"{reason} {n} 件"
        + (_base_price_date_detail(skips) if reason == BASE_PRICE_DATE_MISMATCH else "")
        for reason, n in ranked
    ]
    return f"基準の値段が取れず飛ばした {market} の銘柄 {len(skips)} 件: {', '.join(parts)}"


def _base_price_skip_cause(market: str) -> str:
    """線を超えた文の後ろに足す、基準の値段の飛ばしの文を返す。飛ばしが無ければ空（#1662）。"""
    summary = _base_price_skip_summary(market)
    return f"。{summary}" if summary else ""


def _notify_base_price_skips(market_totals: dict[str, int]) -> None:
    """線の下でも基準の値段で飛ばした jp の銘柄があれば、回に1通にまとめて知らせる（#1662）。

    銘柄ごとの WARNING のログにしか出ないと、jp の予想が欠けた朝の原因が 8:50 までに分からない。
    """
    market = _ORDER_MARKET
    summary = _base_price_skip_summary(market)
    if not summary:
        return
    message = f"{summary}（{market} の対象 {market_totals.get(market, 0)}）"
    logger.warning("[3/6] 予測 (production): %s", message)
    _notify_stage_failure(
        f"[3/6] 予測 (production) の {market} の基準の値段", RuntimeError(message)
    )


def _raise_if_order_market_predictions_missing(
    market_totals: dict[str, int], output_rows: list
) -> None:
    """発注する市場の予想の欠けが線を超えた回を NonRetryableJobError で失敗にする（#1595）。

    success で終わると同じ朝の補完が動かず、印が立たないまま 8:50 の新規が止まる。
    呼び出し元は後の段と知らせの後に呼ぶ。その回の中では道を頭から流し直さず、補完に任せる。
    """
    gap = _order_market_prediction_gap(market_totals, output_rows)
    if gap is not None:
        raise NonRetryableJobError(f"[3/6] 予測 (production): {gap}")
