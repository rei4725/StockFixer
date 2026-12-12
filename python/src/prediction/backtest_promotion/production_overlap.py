"""取っておく日のうち、今の production の学習に入った見込みの日を数える（#2957）。

候補は締め日より前の行だけで学ぶが、production には締め日の切り分けが無い。週次の昇格で
production になった challenger は全部の行で学ぶので、取っておく日を学び終えていることがある。
その日で比べると production だけが学習済みの日で測られる。

統合モデルのファイルには学習の行の最後の日が残っていない（モデルの実物だけを書く）。
入れ替え・戻し・昇格は copy_with_backup（shutil.copy2）で上書きし、ファイルの更新時刻は
写し元を学んだ時刻のまま残るので、production のファイルの更新時刻を学んだ時刻とみなす。

日 d の行の y は d より後の足の終値で、日付 D の足は早くても D の UTC の日中に引ける。
したがって学んだ時刻の UTC の日付より前の日だけが学習に入りうる。その日を全部数える
（学習に入らなかった日も数えうるが、重なりを見落とす側には倒れない）。

夜間の仮の入れ替えで本番に置いた候補は締め日より前の行だけで学ぶ。入れ替えた夜に、その締め日を
本番のファイルの印（更新時刻と大きさ）と一緒に本番のモデルの隣に残し、印が今の本番のファイルと
合うときだけ締め日より前の日を重なりに数える。週次の昇格や戻しで本番のファイルが替われば印が
合わなくなり、記録を使わず更新時刻で数える（#3157）。
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.prediction.backtest_promotion.state import SWAP_PRODUCTION_NAMES, _unified_dir
from src.utils.atomic_json import write_json_atomic
from src.utils.logger import get_logger

logger = get_logger(__name__)

_SWAP_TRAIN_END_FILE = "swap_train_end.json"


def _swap_train_end_path() -> Path:
    return Path(_unified_dir()) / _SWAP_TRAIN_END_FILE


def _production_fingerprint() -> dict[str, list[int]]:
    """本番のファイルごとの [更新時刻 ns, 大きさ]。"""
    marks: dict[str, list[int]] = {}
    for name in SWAP_PRODUCTION_NAMES:
        stat = os.stat(os.path.join(_unified_dir(), f"{name}.joblib"))
        marks[name] = [stat.st_mtime_ns, stat.st_size]
    return marks


def record_swapped_train_end(train_end: str) -> None:
    """入れ替えた候補の締め日（YYYY-MM-DD）を、今の本番のファイルの印と一緒に残す。"""
    write_json_atomic(
        _swap_train_end_path(),
        {"train_end_date": train_end, "production": _production_fingerprint()},
    )


def swapped_train_end() -> pd.Timestamp | None:
    """今の本番が仮の入れ替えで置いた候補なら、その締め日。そうでなければ None。

    記録が無い・読めない・本番のファイルの印が記録と違う（入れ替えの後に本番が替わった）
    ときは None を返し、更新時刻で数える側に倒す。
    """
    path = _swap_train_end_path()
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if data.get("production") != _production_fingerprint():
            return None
        return pd.Timestamp(str(data["train_end_date"])).normalize()
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        logger.error("入れ替えた候補の締め日の記録を読めなかった", exc_info=True)
        return None


def production_trained_at() -> datetime:
    """production の統合モデルのファイルの更新時刻（UTC）の最も新しいものを返す。

    Raises:
        FileNotFoundError: production のファイルが無いとき（比べられないので評価を失敗にする）
    """
    times = []
    for name in SWAP_PRODUCTION_NAMES:
        path = os.path.join(_unified_dir(), f"{name}.joblib")
        times.append(datetime.fromtimestamp(os.path.getmtime(path), tz=timezone.utc))
    return max(times)


def overlap_dates(dates: list[pd.Timestamp], trained_at: datetime) -> list[str]:
    """取っておく日のうち、trained_at に学んだモデルの学習に入りうる日（古い順）を返す。"""
    trained_day = pd.Timestamp(trained_at.astimezone(timezone.utc).date())
    return [
        pd.Timestamp(d).strftime("%Y-%m-%d")
        for d in sorted(dates)
        if pd.Timestamp(d).normalize() < trained_day
    ]


def overlap_dates_before(dates: list[pd.Timestamp], train_end: pd.Timestamp) -> list[str]:
    """取っておく日のうち、締め日 train_end より前の日（古い順）を返す。"""
    return [
        pd.Timestamp(d).strftime("%Y-%m-%d")
        for d in sorted(dates)
        if pd.Timestamp(d).normalize() < train_end
    ]
