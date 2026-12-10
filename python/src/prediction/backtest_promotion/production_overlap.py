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
"""

from __future__ import annotations

import os
from datetime import datetime, timezone

import pandas as pd

from src.prediction.backtest_promotion.state import SWAP_PRODUCTION_NAMES, _unified_dir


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
