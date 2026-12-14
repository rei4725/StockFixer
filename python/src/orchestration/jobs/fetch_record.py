"""日次の [1/6] データ取得の市場ごとの数と銘柄の一覧を results/data_fetch に残す（#2478）。

今までは取得の数が線の判定と Discord の知らせにしか使われず、何もない日と線の下のスキップの
数はログの行にだけあり、ログが回ると読み返せなかった。ここでは1日1件の JSON（ファイル名は
JST の日付）を書くだけで、取得の線の判定・知らせ・予想・発注には効かない。
同じ日のやり直しは上書きする。書けなくても例外は外に出さず、logger.error に残す。
"""

import os
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any, Optional

from src.market_data.batch_db_write import has_price_step
from src.utils.atomic_json import write_json_atomic
from src.utils.data_path_utils import get_results_dir
from src.utils.japan_time import isoformat_utc, now_jst
from src.utils.logger import get_logger

if TYPE_CHECKING:
    from src.domain.types import BatchResult

logger = get_logger(__name__)

FETCH_RECORD_SUBDIR = "data_fetch"


@dataclass
class MarketFetchCounts:
    """1つの市場の対象・成功・スキップ（内訳つき）・エラーと、足の欠けの数。

    スキップの内訳は、段差の足 → 相場の指標の止まり・欠け → そのほか の順に1つにだけ数える。
    stale_bar_lags は成功に数えられた銘柄のうち、営業日の足が欠けたまま特徴量を作った数（#2320）。
    """

    market: str
    total: int = 0
    succeeded: int = 0
    skipped: int = 0
    skipped_price_step: int = 0
    skipped_macro: int = 0
    skipped_other: int = 0
    failed: int = 0
    stale_bar_lags: int = 0


@dataclass
class FetchErrorSymbol:
    """取得のエラーの1銘柄。"""

    market: str
    symbol: str
    error: str


@dataclass
class FetchSymbol:
    """スキップで外した1銘柄（段差の足・相場の指標・そのほかの一覧で使う）。"""

    market: str
    symbol: str


@dataclass
class OtherSkipSymbol:
    """そのほかで外した1銘柄と、取れた足の行の数・最後の行の日・品質の検査の名前（#3254）。"""

    market: str
    symbol: str
    raw_rows: int = 0
    last_raw_date: Optional[str] = None
    checks: list[str] = field(default_factory=list)


def _other_skip(item: object, market: str, symbol: str) -> OtherSkipSymbol:
    """飛ばしの結果の raw_data と quality_result から、そのほかの1件を組む。"""
    raw = _field(item, "raw_data")
    rows = len(raw) if raw is not None else 0
    last_date: Optional[str] = None
    if rows > 0:
        try:
            last_date = raw.index[-1].strftime("%Y-%m-%d")
        except AttributeError:
            last_date = str(raw.index[-1])
    quality = _field(item, "quality_result")
    issues = getattr(quality, "issues", None) or []
    checks = [str(getattr(i, "check", "")) for i in issues]
    return OtherSkipSymbol(
        market=market, symbol=symbol, raw_rows=rows, last_raw_date=last_date, checks=checks
    )


@dataclass
class StaleBarSymbol:
    """営業日の足が欠けたまま特徴量を作った1銘柄。"""

    market: str
    symbol: str
    last_bar: str
    days: int


@dataclass
class DataFetchRecord:
    """日次の取得の1回分の数と銘柄の一覧。"""

    total: int
    markets: list[MarketFetchCounts] = field(default_factory=list)
    failed_symbols: list[FetchErrorSymbol] = field(default_factory=list)
    price_step_symbols: list[FetchSymbol] = field(default_factory=list)
    stale_bar_symbols: list[StaleBarSymbol] = field(default_factory=list)
    skipped_macro_symbols: list[FetchSymbol] = field(default_factory=list)
    skipped_other_symbols: list[OtherSkipSymbol] = field(default_factory=list)


def _field(item: object, name: str) -> Any:
    """結果（dict か属性を持つ物）から値を返す。無ければ None。"""
    if isinstance(item, dict):
        return item.get(name)
    return getattr(item, name, None)


def _key(item: object) -> tuple[str, str]:
    return str(_field(item, "market")), str(_field(item, "symbol"))


def build_fetch_record(
    total: int,
    batch_result: "BatchResult",
    market_totals: Optional[dict[str, int]] = None,
) -> DataFetchRecord:
    """取得の結果から1回分の記録を組む。市場と一覧の並びは市場と銘柄の順にする。"""
    counts: dict[str, MarketFetchCounts] = {}

    def _counts(market: str) -> MarketFetchCounts:
        return counts.setdefault(market, MarketFetchCounts(market=market))

    for market, n in (market_totals or {}).items():
        _counts(str(market)).total = int(n)
    for item in batch_result.succeeded:
        _counts(_key(item)[0]).succeeded += 1

    macro_keys = {_key(s) for s in batch_result.macro_stale} | {
        _key(s) for s in batch_result.macro_missing
    }
    price_steps: list[FetchSymbol] = []
    macro_skips: list[FetchSymbol] = []
    other_skips: list[OtherSkipSymbol] = []
    for item in batch_result.skipped:
        market, symbol = _key(item)
        c = _counts(market)
        c.skipped += 1
        if has_price_step(_field(item, "quality_result")):
            c.skipped_price_step += 1
            price_steps.append(FetchSymbol(market=market, symbol=symbol))
        elif (market, symbol) in macro_keys:
            c.skipped_macro += 1
            macro_skips.append(FetchSymbol(market=market, symbol=symbol))
        else:
            c.skipped_other += 1
            other_skips.append(_other_skip(item, market, symbol))

    failed_symbols: list[FetchErrorSymbol] = []
    for item in batch_result.failed:
        market, symbol = _key(item)
        _counts(market).failed += 1
        failed_symbols.append(
            FetchErrorSymbol(market=market, symbol=symbol, error=str(_field(item, "error")))
        )

    stale_symbols: list[StaleBarSymbol] = []
    for lag in batch_result.stale_bar_lags:
        _counts(lag.market).stale_bar_lags += 1
        stale_symbols.append(
            StaleBarSymbol(
                market=lag.market, symbol=lag.symbol, last_bar=lag.last_bar, days=lag.days
            )
        )

    if not market_totals:
        # 市場ごとの対象が渡らない回は、結果の数から組む
        for c in counts.values():
            c.total = c.succeeded + c.skipped + c.failed

    def by_symbol(x: Any) -> tuple[str, str]:
        return (x.market, x.symbol)

    return DataFetchRecord(
        total=total,
        markets=[counts[m] for m in sorted(counts)],
        failed_symbols=sorted(failed_symbols, key=by_symbol),
        price_step_symbols=sorted(price_steps, key=by_symbol),
        stale_bar_symbols=sorted(stale_symbols, key=by_symbol),
        skipped_macro_symbols=sorted(macro_skips, key=by_symbol),
        skipped_other_symbols=sorted(other_skips, key=by_symbol),
    )


def get_fetch_record_dir() -> str:
    """記録の置き場（results/data_fetch）を返す。"""
    return os.path.join(get_results_dir(), FETCH_RECORD_SUBDIR)


def write_fetch_record(
    record: DataFetchRecord, out_dir: Optional[str] = None, now: Optional[datetime] = None
) -> Optional[str]:
    """記録を <out_dir>/<JST の日付>.json に書き、書いたパスを返す（失敗したら None）。"""
    try:
        stamp = now if now is not None else now_jst()
        target_dir = out_dir if out_dir is not None else get_fetch_record_dir()
        os.makedirs(target_dir, exist_ok=True)
        date_key = stamp.strftime("%Y-%m-%d")
        payload = {"date": date_key, "recorded_at": isoformat_utc(), **asdict(record)}
        path = os.path.join(target_dir, f"{date_key}.json")
        write_json_atomic(path, payload)
        return path
    except Exception as e:
        logger.error("日次の取得の記録を書けず: %s", e, exc_info=True)
        return None


def record_fetch(
    total: int,
    batch_result: "BatchResult",
    market_totals: Optional[dict[str, int]] = None,
) -> Optional[str]:
    """取得の記録を組んで書く。組めなくても書けなくても例外は外に出さない。"""
    try:
        record = build_fetch_record(total, batch_result, market_totals)
    except Exception as e:
        logger.error("日次の取得の記録を組めず: %s", e, exc_info=True)
        return None
    return write_fetch_record(record)
