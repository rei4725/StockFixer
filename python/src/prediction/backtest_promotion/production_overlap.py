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
合うときだけ締め日より前の日を重なりに数える。週次の昇格で本番のファイルが替われば印が
合わなくなり、記録を使わず更新時刻で数える（#3157）。記録は印ごとに新しい数件を残し、見張りの
戻しで前に入れ替えた候補に戻ったときも、その候補の締め日で数える（#3170）。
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
# 締め日の記録を残す件数（新しい順）。戻しで遡るのは前の候補1つか2つで足りる（#3170）
SWAP_TRAIN_END_KEEP = 5


def _swap_train_end_path() -> Path:
    return Path(_unified_dir()) / _SWAP_TRAIN_END_FILE


def _production_fingerprint() -> dict[str, list[int]]:
    """本番のファイルごとの [更新時刻 ns, 大きさ]。"""
    marks: dict[str, list[int]] = {}
    for name in SWAP_PRODUCTION_NAMES:
        stat = os.stat(os.path.join(_unified_dir(), f"{name}.joblib"))
        marks[name] = [stat.st_mtime_ns, stat.st_size]
    return marks


def _read_entries() -> list[dict]:
    """記録の締め日と印の組（古い順）。古い1件の形（#3157）は1件の組として読む。

    Raises:
        OSError, ValueError, TypeError: 記録が読めない・形が違うとき
    """
    with open(_swap_train_end_path(), encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise TypeError(f"記録の形が違う: {type(data).__name__}")
    entries = [data] if "entries" not in data else data["entries"]
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        raise TypeError("記録の entries の形が違う")
    return entries


def record_swapped_train_end(train_end: str) -> None:
    """入れ替えた候補の締め日（YYYY-MM-DD）を、今の本番のファイルの印と一緒に足す。

    前に入れ替えた候補の記録も新しい SWAP_TRAIN_END_KEEP 件まで残し、見張りの戻しや
    _undo_swap で前の候補の印に戻ったときも、その締め日で数えられるようにする（#3170）。
    同じ印の古い記録は除く。前の記録が読めなければ捨てて書き直す。
    """
    fingerprint = _production_fingerprint()
    entries: list[dict] = []
    if _swap_train_end_path().exists():
        try:
            entries = _read_entries()
        except (OSError, ValueError, TypeError):
            logger.error("前の締め日の記録を読めなかったので、捨てて書き直す", exc_info=True)
    entries = [e for e in entries if e.get("production") != fingerprint]
    entries.append({"train_end_date": train_end, "production": fingerprint})
    write_json_atomic(_swap_train_end_path(), {"entries": entries[-SWAP_TRAIN_END_KEEP:]})


def swapped_train_end() -> pd.Timestamp | None:
    """今の本番が仮の入れ替えで置いた候補なら、その締め日。そうでなければ None。

    記録が無い・読めない・どの記録の印も今の本番のファイルと違う（週次の昇格や手で流す学習で
    本番が替わった）ときは None を返し、更新時刻で数える側に倒す。
    """
    if not _swap_train_end_path().exists():
        return None
    try:
        entries = _read_entries()
        fingerprint = _production_fingerprint()
        for entry in reversed(entries):
            if entry.get("production") == fingerprint:
                return pd.Timestamp(str(entry["train_end_date"])).normalize()
        return None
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
