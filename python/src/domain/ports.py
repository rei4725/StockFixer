"""ヘキサゴナルアーキテクチャ ポート定義

ドメイン層がインフラ層の実装詳細を知らずに依存できるインターフェース群。
アダプター実装は src/infrastructure/ に置く。
"""

from abc import ABC, abstractmethod
from datetime import datetime
from enum import Enum
from typing import Any, Optional

import pandas as pd

from src.domain.types import OrderRunSummary, TradeDiffRecord


class AlertLevel(Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class BrokerPort(ABC):
    """証券会社との注文・照会操作を抽象化するポート"""

    broker_name: str = "base"

    @abstractmethod
    def get_token(self) -> str:
        """認証トークンを取得・更新して返す"""

    def check_order_ready(self) -> None:
        """発注の回の始めに注文に要る設定の欠けを確かめる。既定は何もしない（#1757）"""

    @abstractmethod
    def send_order(
        self,
        symbol: str,
        side: int,
        qty: int,
        price: float = 0.0,
        order_type: int = 10,
    ) -> dict[str, Any]:
        """注文を発注する"""

    @abstractmethod
    def cancel_order(self, order_id: str) -> dict[str, Any]:
        """注文をキャンセルする"""

    @abstractmethod
    def get_positions(self) -> list[dict[str, Any]]:
        """保有ポジション一覧を返す"""

    @abstractmethod
    def get_balance(self) -> float:
        """現金余力（円）を返す"""

    @abstractmethod
    def get_orders(self) -> list[dict[str, Any]]:
        """当日の注文一覧を返す"""

    def get_short_positions(self) -> list[dict[str, Any]]:
        return []


class PredictionResultRepository(ABC):
    """予測結果（prediction_results）の読み取りポート。

    prediction_results は prediction BC が書く所有テーブルである。trading（発注・引け前アラート）
    と reporting（Discord / API の予測表示）はこのポート越しにのみ読む。
    書き込みは所有者である prediction BC が直接行うため、ポートには載せない。
    """

    @abstractmethod
    def latest_timestamp(self, model_version: Optional[str] = None) -> Optional[str]:
        """最新の predicted_at を返す。なければ None"""

    @abstractmethod
    def results_at(
        self,
        predicted_at: Optional[str] = None,
        market: Optional[str] = None,
        top_n: Optional[int] = None,
        worst_n: Optional[int] = None,
    ) -> pd.DataFrame:
        """指定時点（None なら最新）の予測結果を diff_ratio 順で返す"""

    @abstractmethod
    def markets_at(self, predicted_at: Optional[str] = None) -> list:
        """指定時点（None なら最新）の予測結果に含まれるマーケット一覧を返す"""

    @abstractmethod
    def get_latest_by_market(self, market: str) -> pd.DataFrame:
        """マーケットごとに銘柄別最新予測を取得する（発注パイプライン用）"""

    def recent_h1_ratios(self, market: str, runs: int = 60) -> pd.DataFrame:
        """銘柄ごとの直近の回の h1 の予想変化率（symbol, predicted_at, diff_ratio）を返す。

        閾値の倍率（#3854）に使う。実装は、今の production の版の境より後の回だけを返す
        （境が分からなければ絞らない。#3906）。既定は空で、倍率は 1.0 になる。
        """
        return pd.DataFrame(columns=["symbol", "predicted_at", "diff_ratio"])


class OrderRunSink(ABC):
    """発注実行サマリーの書き込みポート。

    trading BC は自らの実行結果を記録するが、記録先（テーブル・DB）を知らない。
    実装は src/infrastructure/persistence/ に置き、合成ルートが注入する。
    """

    @abstractmethod
    def save(self, summary: OrderRunSummary) -> None:
        """発注実行サマリーを 1 件保存する"""


class TradeDiffSink(ABC):
    """paper / real 約定価格の乖離記録の書き込みポート。

    trading BC は自らの約定結果を記録するが、記録先（テーブル・DB）を知らない。
    実装は src/infrastructure/persistence/ に置き、合成ルートが注入する。
    """

    @abstractmethod
    def record(self, record: TradeDiffRecord) -> None:
        """約定乖離レコードを 1 件記録する（同一キーは上書き）"""


class AnalyticsQuery(ABC):
    """reporting BC 向けの読み取り専用問い合わせポート。

    reporting は整形屋であり、データを自分で取りに行かない。最外周の入口
    （run_*.py / orchestration / Discord Bot / api）がこのポートを構築して渡す。

    メソッド数が 10 を超えた場合はファサード化の兆候とみなし、設計を見直すこと。
    """

    @abstractmethod
    def paper_real_diff_summary(self, recent_days: int = 7) -> dict:
        """直近期間の paper / real 乖離サマリーを返す"""

    @abstractmethod
    def drift_summary(
        self,
        horizon: int = 1,
        recent_n: int = 30,
        model_name: str = "production",
        raise_on_error: bool = False,
        since: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """銘柄ごとに直近 recent_n 件の方向正解率・平均誤差を返す（model_name の採点だけ）。

        列: market, symbol, direction_accuracy, mean_abs_error, n_samples
        raise_on_error が True なら読み込みの失敗を空の表にせず投げる（#1306）
        since を渡すと、その時刻より後の predicted_at の行だけを窓に入れる（production の
        版の境。None なら絞らない。#2576）
        """

    @abstractmethod
    def prediction_accuracy(
        self,
        market: Optional[str] = None,
        symbol: Optional[str] = None,
        horizon: int = 1,
        limit: int = 500,
        raise_on_error: bool = False,
    ) -> pd.DataFrame:
        """予測精度の明細を predicted_at 降順で返す

        raise_on_error が True なら読み込みの失敗を空の表にせず投げる（#1306）
        """

    @abstractmethod
    def weekly_accuracy_snapshots(self, n_weeks: int = 4) -> pd.DataFrame:
        """直近 n_weeks 週分の週次精度スナップショットを week_start 降順で返す"""


class StockFeatureRepository(ABC):
    """株式特徴量の永続化ポート"""

    @abstractmethod
    def upsert(self, market: str, symbol: str, df: pd.DataFrame) -> None:
        """特徴量データを保存する（べき等）"""

    @abstractmethod
    def load(self, market: str, symbol: str) -> Optional[pd.DataFrame]:
        """1銘柄分の特徴量を読み込む"""

    @abstractmethod
    def load_all(self) -> pd.DataFrame:
        """全銘柄の特徴量を読み込む"""

    @abstractmethod
    def get_all_symbols(self) -> list:
        """全銘柄の (market, symbol) タプルリストを返す"""


class NotificationPort(ABC):
    """外部通知サービスのポート"""

    @abstractmethod
    def send_message(self, message: str, webhook_url: Optional[str] = None) -> bool:
        """メッセージを送信する。成功時 True を返す。"""

    @abstractmethod
    def send_alert(self, title: str, message: str, level: AlertLevel = AlertLevel.INFO) -> bool:
        """アラートを送信する。成功時 True を返す。"""


class MarketDataPort(ABC):
    """市場データ取得のポート"""

    @abstractmethod
    def get_stock_data(
        self,
        symbol: str,
        market: str,
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        """株価 OHLCV データを取得する"""

    @abstractmethod
    def get_forex_data(
        self,
        pair: str,
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        """為替レートデータを取得する"""

    @abstractmethod
    def get_ohlcv(self, symbol: str, period: str, auto_adjust: bool = True) -> pd.DataFrame:
        """OHLCV データを相対期間で取得する（例: "7d", "1mo"）

        auto_adjust が False なら、配当で調整しない四本値（分割の調整だけが入った値）を返す。
        注文の時の生の値段と比べる読み手が使う（#3955）。
        """

    @abstractmethod
    def get_latest_price(self, symbol: str) -> float:
        """最新終値を返す。取得失敗時は 0.0 を返す。"""

    def get_splits(self, symbol: str) -> pd.Series | None:
        """株式分割の記録（index=権利落ちの日、値=分割の比）。分からなければ None"""
        return None


class TextReviewPort(ABC):
    """Claude へのテキスト/構造化レビュー要求を抽象化するポート。

    実装は SDK（ANTHROPIC_API_KEY 従量課金）と CLI（Claude Code サブスク認証）の
    2系統。呼び出し元はバックエンドを意識せず complete() のみを使う。
    """

    @abstractmethod
    def complete(
        self,
        *,
        system: str,
        user: str,
        model: str,
        max_tokens: int,
        schema: Optional[dict] = None,
    ) -> str:
        """1往復の補完を行い、応答テキストを返す。

        Args:
            system: システムプロンプト
            user: ユーザープロンプト本文
            model: モデル指定（SDK はフル ID、CLI はエイリアス/フル ID 双方可）
            max_tokens: 最大出力トークン数（CLI ではベストエフォート）
            schema: 指定時は JSON Schema 準拠の JSON 文字列を返すよう要求する

        Returns:
            応答テキスト。schema 指定時は JSON 文字列（呼び出し元が json.loads する）。

        Raises:
            実装依存の例外（API 失敗・バイナリ不在等）。呼び出し元が捕捉する。
        """
