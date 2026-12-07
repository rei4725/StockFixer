"""results/accuracy の採点の JSON の unknown_sector_symbols を日をまたいで集める（#2805）。

書く側（prediction/accuracy_report.py）は、業種を引いた日に、モデル・ホライズンごとの欄へ
業種を引けなかった銘柄（同一業種の上限で1つに数えられる銘柄）を unknown_sector_symbols に書く
（#2596）。ここでは読むだけで、モデル・ホライズン・market・symbol ごとに、出た日数・初めと最後の
日を1行にした表を作る。本番のジョブには組み込まない。

- 鍵の無い欄（古い JSON・業種を引かなかった日）は行を作らず、鍵のある日にも数えない
- n_key_days は、そのモデル・ホライズンの欄に鍵（空のリストを含む）があった日の数。
  n_days との差が、鍵はあったが銘柄が出なかった（空のリストの）日の数になる
- 形の違う要素（dict でない・symbol の無いもの）は飛ばす
- 同じ日に同じ銘柄が2回出ても、出た日数は1日と数える
"""

import pandas as pd

from src.reporting.accuracy_trend import load_accuracy_reports
from src.utils.logger import get_logger

logger = get_logger(__name__)

UNKNOWN_SECTOR_KEY = "unknown_sector_symbols"
_GROUP_COLUMNS = ["model", "horizon", "market", "symbol"]
_ROW_COLUMNS = ["date"] + _GROUP_COLUMNS
_KEY_DAY_COLUMNS = ["date", "model", "horizon"]
TREND_COLUMNS: list[str] = _GROUP_COLUMNS + ["n_days", "first_date", "last_date", "n_key_days"]


def _report_rows(report: dict) -> tuple[list[dict], list[dict]]:
    """1日の JSON から、銘柄の行と、鍵のあった欄の行を返す。"""
    day = str(report.get("date", ""))
    models = report.get("models")
    if not isinstance(models, dict):
        logger.warning("採点の JSON %s に models が無いため飛ばす", day)
        return [], []
    rows: list[dict] = []
    key_days: list[dict] = []
    for model, by_horizon in models.items():
        if not isinstance(by_horizon, dict):
            continue
        for horizon, section in by_horizon.items():
            if not isinstance(section, dict):
                continue
            unknowns = section.get(UNKNOWN_SECTOR_KEY)
            if not isinstance(unknowns, list):
                continue
            key_days.append({"date": day, "model": str(model), "horizon": str(horizon)})
            for item in unknowns:
                if not isinstance(item, dict) or item.get("symbol") in (None, ""):
                    continue
                rows.append(
                    {
                        "date": day,
                        "model": str(model),
                        "horizon": str(horizon),
                        "market": str(item.get("market", "")),
                        "symbol": str(item["symbol"]),
                    }
                )
    return rows, key_days


def build_unknown_sector_trend(reports: list[dict]) -> pd.DataFrame:
    """モデル・ホライズン・market・symbol ごとの1行の表を、出た日数の多い順に返す。"""
    rows: list[dict] = []
    key_days: list[dict] = []
    for report in reports:
        report_rows, report_key_days = _report_rows(report)
        rows.extend(report_rows)
        key_days.extend(report_key_days)
    symbols = pd.DataFrame(rows, columns=_ROW_COLUMNS)
    if symbols.empty:
        return pd.DataFrame(columns=TREND_COLUMNS)
    out = (
        symbols.groupby(_GROUP_COLUMNS, sort=True)
        .agg(
            n_days=("date", "nunique"),
            first_date=("date", "min"),
            last_date=("date", "max"),
        )
        .reset_index()
    )
    keys = pd.DataFrame(key_days, columns=_KEY_DAY_COLUMNS)
    n_key_days = keys.groupby(["model", "horizon"])["date"].nunique().rename("n_key_days")
    out = out.merge(n_key_days.reset_index(), on=["model", "horizon"], how="left")
    for column in ["n_days", "n_key_days"]:
        out[column] = out[column].fillna(0).astype(int)
    out = out.sort_values(
        ["n_days"] + _GROUP_COLUMNS,
        ascending=[False, True, True, True, True],
        kind="stable",
    )
    return out[TREND_COLUMNS].reset_index(drop=True)


def load_unknown_sector_trend(accuracy_dir: str) -> pd.DataFrame:
    """accuracy_dir の JSON を読み、業種不明の銘柄ごとの表を返す。"""
    return build_unknown_sector_trend(load_accuracy_reports(accuracy_dir))
