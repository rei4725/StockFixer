"""日次の採点の結果を results/accuracy/YYYY-MM-DD.json に書き出す（C-011 の2）。

日次パイプラインの [2/6] の採点の後に呼ばれ、production と challenger それぞれの
ホライズンごとの採点の件数・向きの的中率・平均の誤差、4週の平均、外れの大きい銘柄、
市場と業種ごとの内訳を、DB を引かずに読める JSON に残す。業種の内訳は yfinance を
引くため、日次の道の最後（[6/6] の後）に書き足す（#843）。

「今日の採点」は、[3/6] で上書きされる前の prediction_results のスナップショット
（run_accuracy_check が採点した予測そのもの）のうち predicted_at の一番新しい回の行と、
prediction_accuracy の行を (market, symbol, predicted_at) で突き合わせたものとする。採点が 0 件の日も件数 0 で書く。
challenger の欄は、今日と4週のどちらも今の challenger の版の境（challenger_window）より後の
predicted_at の行だけで数え、境の時刻を version_since に書く（#1341）。
production の欄も、今日と4週のどちらも production が最後に変わった時刻（challenger_window の
current_production_changed_at）より後の predicted_at の行だけで数え、境の時刻を version_since に
書く。時刻が分からなければ28日の窓のまま数え、version_since は None にする（#2228）。
2.87.5 から daily_rank_corr と prediction_std は市場と取引日ごとに束ねる（前は predicted_at ごと。#2141）。

設計: ai-company docs/superpowers/specs/2026-10-15-prediction-ops-design.md（土台の2）
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Callable, Iterable

import pandas as pd

from src.domain.daily_rank_corr_basis import DAILY_RANK_CORR_BASIS
from src.prediction import challenger_window
from src.prediction.accuracy_report_summary import (
    _ACCURACY_COLUMNS,
    MAGNITUDE_BASIS,
    _base_days,
    _breakdown,
    _magnitude_breakdown,
    _summary,
    _top_misses,
    _with_abs_error,
)
from src.prediction.challenger_window import (
    CHALLENGER_LABEL,
    _rows_after,
    filter_current_challenger,
)
from src.prediction.rank_corr_tstat import daily_rank_corr_tstat
from src.utils.atomic_json import write_json_atomic
from src.utils.data_path_utils import ensure_dir, get_accuracy_results_dir, get_results_dir
from src.utils.japan_time import isoformat_utc, now_jst
from src.utils.logger import get_logger

logger = get_logger(__name__)

PRODUCTION_LABEL = "production"
ACCURACY_REPORT_MODELS: tuple[str, ...] = (PRODUCTION_LABEL, "challenger")
ACCURACY_REPORT_HORIZONS: tuple[int, ...] = (1,)
WINDOW_DAYS = 28
# 全体の daily_rank_corr と prediction_std の束ね方の印 DAILY_RANK_CORR_BASIS（#2219）は
# src.domain.daily_rank_corr_basis に置く（#2247）。印の無い古い JSON は predicted_at ごと
TOP_MISSES_N = 10
UNKNOWN_SECTOR = "UNKNOWN"
# 予想の動きの大きさの内訳（by_magnitude）の分位の数 MAGNITUDE_BINS と、件数・的中率の
# 集計の部品は src.prediction.accuracy_report_summary に置く（#3166）

# run_accuracy_check と同じ件数だけスナップショットを読む
_SNAPSHOT_LIMIT = 5000
# 1日 約700銘柄 × 2モデル × 4週の営業日を十分に覆う件数
_HISTORY_LIMIT = 100_000
_KEY = ["market", "symbol", "predicted_at"]

SectorGetter = Callable[[str, str], str]


def _four_week_summary(rows: pd.DataFrame) -> dict:
    """4週の窓の行を通した平均と、日ごとの的中率の平均を返す（日は予想の基準の日）。"""
    summary = _summary(rows)
    if rows.empty:
        summary.update({"n_days": 0, "daily_direction_accuracy_mean": None, "by_market": {}})
        return summary
    days = _base_days(rows)
    daily = rows.dropna(subset=["direction_match"]).groupby(days)["direction_match"]
    daily_rates = daily.apply(lambda s: s.astype(bool).mean())
    summary.update(
        {
            "n_days": int(days.nunique()),
            "daily_direction_accuracy_mean": (
                float(daily_rates.mean()) if len(daily_rates) else None
            ),
            "by_market": _breakdown(rows, rows["market"]),
        }
    )
    return summary


def four_week_rank_corr_tstat(window_rows: pd.DataFrame, horizon: int) -> dict:
    """4週の窓の日ごとの順位相関の Newey-West の t と日数を、全体と市場ごとに返す（#2519）。

    日は four_week の daily_rank_corr と同じ市場と取引日の束。ラグは horizon - 1。
    four_week の欄の形は変えず、モデル・ホライズンの欄の daily_rank_corr_tstat に置く。
    """
    window = _with_abs_error(window_rows)
    by_market = {
        str(market): daily_rank_corr_tstat(group, horizon)
        for market, group in window.groupby(window["market"], sort=True)
    }
    return {
        "window": "four_week",
        "lag": max(0, horizon - 1),
        **daily_rank_corr_tstat(window, horizon),
        "by_market": by_market,
    }


def _safe_sector(sector_getter: SectorGetter, market: str, symbol: str) -> str:
    try:
        return str(sector_getter(market, symbol)) or UNKNOWN_SECTOR
    except Exception as e:
        logger.warning("業種の取得失敗 %s/%s: %s", market, symbol, e, exc_info=True)
        return UNKNOWN_SECTOR


def _sector_breakdowns(
    today_rows: pd.DataFrame, sector_getter: SectorGetter
) -> tuple[dict, dict, list[dict]]:
    """今日の採点の行の業種ごとの内訳・市場ごとの業種の内訳・UNKNOWN の銘柄の一覧を返す。

    市場ごとの業種の内訳（{市場: {業種: _summary}}）は業種ごとの内訳と同じ業種の表から作る。
    業種ごとの内訳は jp と us を混ぜて数えるため、業種の的中の差が市場の割合の差になる（#3322）。
    """
    today, sector_keys, unknowns = _sector_keys(today_rows, sector_getter)
    by_market_sector = {
        str(market): _breakdown(group, sector_keys.loc[group.index])
        for market, group in today.groupby(today["market"], sort=True)
    }
    return _breakdown(today, sector_keys), by_market_sector, unknowns


def _sector_breakdown_with_unknowns(
    today_rows: pd.DataFrame, sector_getter: SectorGetter
) -> tuple[dict, list[dict]]:
    """今日の採点の行の業種ごとの内訳と、業種を引けず UNKNOWN にした銘柄の一覧を返す。"""
    today, sector_keys, unknowns = _sector_keys(today_rows, sector_getter)
    return _breakdown(today, sector_keys), unknowns


def _sector_keys(
    today_rows: pd.DataFrame, sector_getter: SectorGetter
) -> tuple[pd.DataFrame, pd.Series, list[dict]]:
    """今日の採点の行と、行ごとの業種名と、業種を引けず UNKNOWN にした銘柄の一覧を返す。

    業種は銘柄ごとに1回だけ引く。一覧は {market, symbol} を銘柄の順に並べる（#2596）。
    """
    today = _with_abs_error(today_rows)
    sectors: dict[tuple[str, str], str] = {}
    for market, symbol in today[["market", "symbol"]].drop_duplicates().itertuples(index=False):
        sectors[(market, symbol)] = _safe_sector(sector_getter, market, symbol)
    sector_keys = pd.Series(
        [sectors[(m, s)] for m, s in zip(today["market"], today["symbol"])],
        index=today.index,
        dtype=object,
    )
    unknowns = [
        {"market": str(m), "symbol": str(s)}
        for m, s in sorted(k for k, sector in sectors.items() if sector == UNKNOWN_SECTOR)
    ]
    return today, sector_keys, unknowns


def _sector_breakdown(today_rows: pd.DataFrame, sector_getter: SectorGetter) -> dict:
    """今日の採点の行の業種ごとの内訳を返す（引けない銘柄は UNKNOWN）。"""
    return _sector_breakdown_with_unknowns(today_rows, sector_getter)[0]


def build_horizon_report(
    today_rows: pd.DataFrame,
    window_rows: pd.DataFrame,
    sector_getter: SectorGetter | None,
    top_n: int = TOP_MISSES_N,
) -> dict:
    """1つのモデル・ホライズンの欄を作る。

    Args:
        today_rows: 今日採点した prediction_accuracy の行
        window_rows: 4週の窓に入る prediction_accuracy の行（今日の分を含む）
        sector_getter: (market, symbol) → 業種名（None なら業種を引かず by_sector は空）
        top_n: 外れの大きい銘柄の件数
    """
    today = _with_abs_error(today_rows)
    window = _with_abs_error(window_rows)

    report = _summary(today)
    report.update(
        {
            "four_week": _four_week_summary(window),
            "top_misses": _top_misses(today, top_n),
            "by_market": _breakdown(today, today["market"]),
            "by_magnitude": _magnitude_breakdown(today),
            "magnitude_basis": MAGNITUDE_BASIS,
            "by_sector": (
                _sector_breakdown(today_rows, sector_getter) if sector_getter is not None else {}
            ),
        }
    )
    return report


def _today_rows(model_rows: pd.DataFrame, snapshot: pd.DataFrame, model: str) -> pd.DataFrame:
    """prediction_results のスナップショットの一番新しい回の予測の採点の行を返す。

    保存は銘柄ごとの Delete-Insert のため、その回で予想が出なかった銘柄は前の回の
    行がスナップショットに残る（#959）。一番新しい回は predicted_at の最大で決め、
    前の回の行は今日の採点に入れない（1回の予測は全銘柄で同じ predicted_at を持つ）。
    """
    if model_rows.empty or snapshot is None or snapshot.empty:
        return model_rows.iloc[0:0]
    keys = snapshot[_KEY].drop_duplicates().astype(str)
    latest_at = keys["predicted_at"].max()
    is_latest = keys["predicted_at"] == latest_at
    n_old = int((~is_latest).sum())
    if n_old:
        logger.info(
            "採点の JSON: %s のスナップショットの前の回の行を %d件 除く（今の回=%s）",
            model,
            n_old,
            latest_at,
        )
    return model_rows.merge(keys[is_latest], on=_KEY, how="inner")


def _earlier_runs_today(model_rows: pd.DataFrame, snapshot: pd.DataFrame) -> dict | None:
    """スナップショットの前の回の行のうち採点のある行を、今日の欄とは別に返す（#3145）。

    足が遅れて次の朝に採点された前の回の予想は、4週の窓にだけ入り今日の欄に残らない。
    model_rows は版の境で絞った後の行を渡し、境より前の行（previous_version_today）と
    重ねない。採点のある行が無ければ None。今日の欄と4週の窓の数え方は変えない。
    """
    if model_rows.empty or snapshot is None or snapshot.empty:
        return None
    keys = snapshot[_KEY].drop_duplicates().astype(str)
    earlier_keys = keys[keys["predicted_at"] != keys["predicted_at"].max()]
    earlier = _with_abs_error(model_rows.merge(earlier_keys, on=_KEY, how="inner"))
    if earlier.empty:
        return None
    section = _summary(earlier)
    section["by_market"] = _breakdown(earlier, earlier["market"])
    section["rows"] = [
        {"market": str(m), "symbol": str(s), "predicted_at": str(p)}
        for m, s, p in sorted(earlier[_KEY].itertuples(index=False, name=None))
    ]
    return section


def _previous_version_today(
    all_rows: pd.DataFrame,
    kept_rows: pd.DataFrame,
    snapshot: pd.DataFrame,
    model: str,
    version_since: str | None,
) -> dict | None:
    """今日の採点の行のうち版の境より前のもの（前の版の予想）の採点を返す（#2907）。

    入れ替え・学び直しの翌朝は、今日採点した予想を前の版が出しているので、今の版の欄は
    0件になる。その日の採点がどの日の JSON にも残らないよう、別の欄に書く。境より前の行が
    無ければ None。今の版の欄と4週の窓の数え方は変えない。
    """
    if version_since is None:
        return None
    today_all = _today_rows(all_rows, snapshot, model)
    if today_all.empty:
        return None
    kept_keys = set(kept_rows[_KEY].astype(str).itertuples(index=False, name=None))
    is_before = [key not in kept_keys for key in today_all[_KEY].itertuples(index=False, name=None)]
    before = _with_abs_error(today_all[is_before])
    if before.empty:
        return None
    previous = _summary(before)
    previous.update(
        {
            "by_market": _breakdown(before, before["market"]),
            "top_misses": _top_misses(before, TOP_MISSES_N),
            "version_until": version_since,
        }
    )
    return previous


def _filter_current_production(model_rows: pd.DataFrame) -> tuple[pd.DataFrame, str | None]:
    """production の行を、production が最後に変わった時刻より後の predicted_at に絞る（#2228）。

    採点の行は版にかかわらず model_name="production" なので、入れ替え・戻しの前の予想の行が
    28日の窓に混ざる。時刻が分からなければ絞らない（28日の窓のまま）。境の時刻を返す。
    """
    changed_at = challenger_window.current_production_changed_at()
    if changed_at is None:
        logger.info("採点の JSON: production の版の境が分からないため28日の窓のまま数える")
        return model_rows, None
    version_since = changed_at.isoformat()
    kept = _rows_after(model_rows, changed_at) if not model_rows.empty else model_rows
    logger.info(
        "採点の JSON: production の版の境=%s より前の行を %d件 除く（残り %d件）",
        version_since,
        len(model_rows) - len(kept),
        len(kept),
    )
    return kept, version_since


def _load_accuracy(horizon: int) -> pd.DataFrame:
    from src.prediction.db import load_prediction_accuracy

    # 読み込みの失敗は0件の JSON にせず投げ、呼び出し元の知らせに乗せる（#1283）
    rows = load_prediction_accuracy(horizon=horizon, limit=_HISTORY_LIMIT, raise_on_error=True)
    if rows is None or rows.empty:
        return pd.DataFrame(columns=_ACCURACY_COLUMNS)
    rows = rows.copy()
    for col in _KEY + ["model_name"]:
        rows[col] = rows[col].astype(str)
    return rows


def _load_snapshot(model: str) -> pd.DataFrame:
    from src.prediction.db import load_prediction_results

    snapshot = load_prediction_results(
        limit=_SNAPSHOT_LIMIT, model_version=model, raise_on_error=True
    )
    if snapshot is None or snapshot.empty:
        return pd.DataFrame(columns=_KEY)
    return snapshot


@dataclass
class DailyAccuracyReport:
    """今日の採点の JSON の材料。

    prepare_daily_accuracy_report が [3/6] の保存の前に作り、業種の内訳（by_sector）は
    write に業種の引き方を渡したときに埋める。業種は yfinance を銘柄ごとに引くため
    約700銘柄で数分かかり、日次の道では [6/6] の後に回す（#843）。
    """

    report_date: date
    output_dir: str
    sections: dict[str, dict[str, dict]]
    today_rows: dict[tuple[str, str], pd.DataFrame] = field(default_factory=dict)

    def write(self, sector_getter: SectorGetter | None) -> str:
        """JSON を output_dir/YYYY-MM-DD.json に書き、そのパスを返す。

        Args:
            sector_getter: (market, symbol) → 業種名（None なら業種を引かず by_sector は空、
                unknown_sector_symbols と by_market_sector の欄も足さない）
        """
        if sector_getter is not None:
            for (model, horizon), rows in self.today_rows.items():
                section = self.sections[model][horizon]
                by_sector, by_market_sector, unknowns = _sector_breakdowns(rows, sector_getter)
                section["by_sector"] = by_sector
                # 同一業種の上限で1つに数えられる業種不明の銘柄を読み返せるように残す（#2596）
                section["unknown_sector_symbols"] = unknowns
                # 業種の的中を市場の割合と切り分けて読めるよう、市場ごとに切って残す（#3322）
                section["by_market_sector"] = by_market_sector

        report = {
            "date": self.report_date.isoformat(),
            "generated_at": isoformat_utc(),
            "window_days": WINDOW_DAYS,
            "daily_rank_corr_basis": DAILY_RANK_CORR_BASIS,
            "models": self.sections,
        }

        ensure_dir(self.output_dir)
        path = os.path.join(self.output_dir, f"{self.report_date.isoformat()}.json")
        write_json_atomic(path, report, allow_nan=False)

        counts = ", ".join(
            f"{model}/h{h}={section['n_scored']}"
            for model, by_h in self.sections.items()
            for h, section in by_h.items()
        )
        logger.info(
            "採点の JSON を保存: %s (%s, 業種=%s)",
            path,
            counts,
            "あり" if sector_getter is not None else "なし",
        )
        return path

    def write_with_sectors(self) -> str:
        """業種を yfinance（get_symbol_sector）から引いて JSON を書き直す。"""
        from src.utils.sector_constraints import get_symbol_sector

        return self.write(get_symbol_sector)


def prepare_daily_accuracy_report(
    report_date: date | None = None,
    models: Iterable[str] = ACCURACY_REPORT_MODELS,
    horizons: Iterable[int] = ACCURACY_REPORT_HORIZONS,
    output_dir: str | None = None,
) -> DailyAccuracyReport:
    """今日の採点の JSON の材料を作る（業種は引かない）。

    [3/6] で prediction_results が上書きされる前に呼ぶこと。

    Args:
        report_date: ファイル名の日付（None なら日本時間の今日）
        models: 書き出すモデル（prediction_accuracy の model_name）
        horizons: 書き出すホライズン
        output_dir: 置き場（None なら results/accuracy）
    """
    if report_date is None:
        report_date = now_jst().date()
    if output_dir is None:
        output_dir = get_accuracy_results_dir(get_results_dir())

    models = tuple(models)
    since = (report_date - timedelta(days=WINDOW_DAYS)).strftime("%Y%m%d")
    snapshots = {model: _load_snapshot(model) for model in models}

    sections: dict[str, dict[str, dict]] = {model: {} for model in models}
    today_by_key: dict[tuple[str, str], pd.DataFrame] = {}
    for horizon in horizons:
        accuracy = _load_accuracy(horizon)
        for model in models:
            model_rows = accuracy[accuracy["model_name"] == model]
            all_rows = model_rows
            version_since = None
            if model == CHALLENGER_LABEL:
                # 学び直す前の版の challenger の採点を混ぜない（#1341）
                model_rows, chal_window = filter_current_challenger(model_rows)
                version_since = chal_window.as_dict()["challenger_trained_at"]
            elif model == PRODUCTION_LABEL:
                # 入れ替え・戻しの前の production の採点を混ぜない（#2228）
                model_rows, version_since = _filter_current_production(model_rows)
            window_rows = model_rows[_base_days(model_rows) >= since]
            today_rows = _today_rows(model_rows, snapshots[model], model)
            section = build_horizon_report(today_rows, window_rows, None)
            if model in (CHALLENGER_LABEL, PRODUCTION_LABEL):
                section["version_since"] = version_since
                # 順位相関の平均が偶然のぶれかを見る t。並べるだけで判定には使わない（#2519）
                section["daily_rank_corr_tstat"] = four_week_rank_corr_tstat(window_rows, horizon)
                previous = _previous_version_today(
                    all_rows, model_rows, snapshots[model], model, version_since
                )
                if previous is not None:
                    # 境より前の予想の今日の採点を残す（#2907）
                    section["previous_version_today"] = previous
                earlier = _earlier_runs_today(model_rows, snapshots[model])
                if earlier is not None:
                    # 足が遅れて今日採点された前の回の予想を残す（#3145）
                    section["earlier_runs_today"] = earlier
            sections[model][str(horizon)] = section
            today_by_key[(model, str(horizon))] = today_rows

    return DailyAccuracyReport(
        report_date=report_date,
        output_dir=output_dir,
        sections=sections,
        today_rows=today_by_key,
    )


def write_daily_accuracy_report(
    report_date: date | None = None,
    models: Iterable[str] = ACCURACY_REPORT_MODELS,
    horizons: Iterable[int] = ACCURACY_REPORT_HORIZONS,
    output_dir: str | None = None,
    sector_getter: SectorGetter | None = None,
) -> str:
    """今日の採点の JSON を業種の内訳つきで一度に書き、そのパスを返す。

    [3/6] で prediction_results が上書きされる前に呼ぶこと。日次の道は業種を引く
    時間で予測を遅らせないよう、prepare_daily_accuracy_report と
    DailyAccuracyReport.write を分けて使う。

    Args:
        report_date: ファイル名の日付（None なら日本時間の今日）
        models: 書き出すモデル（prediction_accuracy の model_name）
        horizons: 書き出すホライズン
        output_dir: 置き場（None なら results/accuracy）
        sector_getter: (market, symbol) → 業種名（None なら yfinance から引く）
    """
    pending = prepare_daily_accuracy_report(report_date, models, horizons, output_dir)
    if sector_getter is None:
        return pending.write_with_sectors()
    return pending.write(sector_getter)
