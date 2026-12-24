"""
バックテストタスク定義

推論対象（ラベル定義 + シグナル変換）をプロトコルとして抽象化する。
新しい推論タスクはこのプロトコルを実装すれば Backtester に差し込める。
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import pandas as pd

from config.settings import BUY_THRESHOLD, MIN_CHANGE_RATIO
from src.domain.threshold_floor import floor_base_threshold, small_change_mask
from src.domain.threshold_scale import threshold_scale_series


def _build_threshold_series(
    pred: pd.Series,
    base_threshold: float,
    window: int = 20,
    min_scale: float = 0.5,
    max_scale: float = 2.0,
) -> pd.Series:
    """予測値の分散に応じて売買閾値を動的調整する。

    基準 (baseline) は前日までの正の rolling std の expanding median とし、
    日 t の閾値が t より後の予測に依らないようにする (#848)。
    基準がまだ無い区間は scale 1.0。
    基準の閾値が 0 以下なら、本番の 8:50 と同じく abs(BUY_THRESHOLD) に置き換える (#3858)。
    """
    base = floor_base_threshold(base_threshold, BUY_THRESHOLD)
    threshold = pd.Series(base, index=pred.index, dtype=float)

    scale = threshold_scale_series(pred, window=window, min_scale=min_scale, max_scale=max_scale)
    return threshold * scale


@runtime_checkable
class BacktestTask(Protocol):
    """
    バックテストタスクのインターフェース。

    Backtester はこのプロトコルに準拠したオブジェクトを受け取り、
    ラベル生成・シグナル変換を委譲する。
    """

    label_col: str
    """DataFrameに追加するラベル列名"""

    def make_labels(self, df: pd.DataFrame) -> pd.Series:
        """
        価格 DataFrame からラベル（教師信号）を生成する。

        Args:
            df: OHLCV + テクニカル指標 DataFrame

        Returns:
            ラベルの pd.Series（インデックスは df と揃える）
        """
        ...

    def make_signal(self, pred: pd.Series) -> pd.Series:
        """
        モデルの予測値からトレードシグナルを生成する。

        Args:
            pred: モデルが出力した予測値 Series

        Returns:
            シグナル Series: 1=buy, -1=sell, 0=hold
        """
        ...


class ReturnRegressionTask:
    """
    翌日リターン回帰タスク。

    ラベル: 翌日変化率 (Close_t+1 - Close_t) / Close_t
    シグナル: pred > threshold → buy(1), pred < -threshold → sell(-1), else hold(0)
    閾値の床は本番の 8:50 と同じ (domain.threshold_floor、#3858)

    これは既存パイプラインの `y` と同一の定義。
    """

    label_col: str = "y"

    def __init__(
        self,
        threshold: float = 0.0,
        adaptive_window: int = 20,
        adaptive_min_scale: float = 0.5,
        adaptive_max_scale: float = 2.0,
    ):
        """
        Args:
            threshold: シグナル発生の閾値（予測変化率の絶対値）。
                       0 以下の場合は本番と同じく abs(BUY_THRESHOLD) を使う (#3858)。
                       どの閾値でも abs(pred) が MIN_CHANGE_RATIO 未満の足は hold。
            adaptive_window: 動的閾値算出に使う予測分散の窓長。
            adaptive_min_scale: 閾値スケールの下限。
            adaptive_max_scale: 閾値スケールの上限。
        """
        self.threshold = threshold
        self.adaptive_window = adaptive_window
        self.adaptive_min_scale = adaptive_min_scale
        self.adaptive_max_scale = adaptive_max_scale

    def make_labels(self, df: pd.DataFrame) -> pd.Series:
        """
        Close 列の翌日変化率を返す。

        Args:
            df: Close 列を含む DataFrame（インデックスは日付）

        Returns:
            翌日変化率の Series（最終行は NaN）
        """
        close = df["Close"] if "Close" in df.columns else df["close"]
        return close.pct_change().shift(-1).rename(self.label_col)

    def make_signal(self, pred: pd.Series) -> pd.Series:
        """
        予測変化率から売買シグナルを生成する。

        Args:
            pred: 予測変化率の Series

        Returns:
            シグナル Series (1=buy, -1=sell, 0=hold)
        """
        signal = pd.Series(0, index=pred.index, name="signal")
        threshold = _build_threshold_series(
            pred,
            self.threshold,
            window=self.adaptive_window,
            min_scale=self.adaptive_min_scale,
            max_scale=self.adaptive_max_scale,
        )
        signal[pred > threshold] = 1
        signal[pred < -threshold] = -1
        # 本番の 8:50 と同じく、変化の小さい予想では買いも売りもしない (R-214・#3858)
        signal[small_change_mask(pred, MIN_CHANGE_RATIO)] = 0
        return signal
