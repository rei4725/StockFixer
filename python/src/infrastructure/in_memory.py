"""インメモリアダプター（テスト用）

各ポートのインメモリ実装。ユニットテストで DuckDB や外部 API なしに動作確認できる。
"""

from datetime import datetime
from typing import Any, Optional

import pandas as pd

from src.domain.ports import (
    AlertLevel,
    AnalyticsQuery,
    BrokerPort,
    MarketDataPort,
    NotificationPort,
    OrderRunSink,
    PredictionResultRepository,
    StockFeatureRepository,
    TextReviewPort,
    TradeDiffSink,
)
from src.domain.types import OrderRunSummary, TradeDiffRecord


class InMemoryPredictionRepository(PredictionResultRepository):
    """インメモリ予測結果リポジトリ（テスト用）。

    add() で prediction_results 相当の行を仕込み、ポートの 4 メソッドで読む。
    意味論は Postgres 実装（src.prediction.db.prediction_results）に合わせる。
    """

    def __init__(self) -> None:
        self._records: list[dict] = []

    def add(self, predicted_at: str, results: list) -> None:
        """予測結果を追加する（PredictionResult などの dataclass か dict を受け取る）"""
        for r in results:
            row = vars(r).copy() if hasattr(r, "__dict__") else dict(r)
            row["predicted_at"] = predicted_at
            self._records.append(row)

    def _frame(self) -> pd.DataFrame:
        return pd.DataFrame(self._records)

    def latest_timestamp(self, model_version: Optional[str] = None) -> Optional[str]:
        rows = [
            r
            for r in self._records
            if model_version is None or r.get("model_version", "production") == model_version
        ]
        if not rows:
            return None
        return max(str(r["predicted_at"]) for r in rows)

    def results_at(
        self,
        predicted_at: Optional[str] = None,
        market: Optional[str] = None,
        top_n: Optional[int] = None,
        worst_n: Optional[int] = None,
    ) -> pd.DataFrame:
        if predicted_at is None:
            predicted_at = self.latest_timestamp()
            if predicted_at is None:
                return pd.DataFrame()
        df = self._frame()
        df = df[df["predicted_at"] == predicted_at]
        if market is not None:
            df = df[df["market"] == market]
        if worst_n is not None:
            return df.sort_values("diff_ratio", ascending=True).head(worst_n).reset_index(drop=True)
        df = df.sort_values("diff_ratio", ascending=False)
        if top_n is not None:
            df = df.head(top_n)
        return df.reset_index(drop=True)

    def markets_at(self, predicted_at: Optional[str] = None) -> list:
        if predicted_at is None:
            predicted_at = self.latest_timestamp()
            if predicted_at is None:
                return []
        return sorted({r["market"] for r in self._records if r["predicted_at"] == predicted_at})

    def get_latest_by_market(self, market: str) -> pd.DataFrame:
        rows = [r for r in self._records if r.get("market") == market]
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        idx = df.groupby("symbol")["predicted_at"].idxmax()
        df = df.loc[idx]
        if "diff_ratio" in df.columns:
            df = df[df["diff_ratio"].notna()].sort_values("diff_ratio", ascending=False)
        return df.reset_index(drop=True)


class InMemoryStockFeatureRepository(StockFeatureRepository):
    """インメモリ株式特徴量リポジトリ（テスト用）"""

    def __init__(self) -> None:
        self._store: dict[tuple[str, str], pd.DataFrame] = {}

    def upsert(self, market: str, symbol: str, df: pd.DataFrame) -> None:
        self._store[(market, symbol)] = df.copy()

    def load(self, market: str, symbol: str) -> Optional[pd.DataFrame]:
        return self._store.get((market, symbol))

    def load_all(self) -> pd.DataFrame:
        if not self._store:
            return pd.DataFrame()
        frames = []
        for (market, symbol), df in self._store.items():
            copy = df.copy()
            copy["market"] = market
            copy["symbol"] = symbol
            frames.append(copy)
        return pd.concat(frames, ignore_index=True)

    def get_all_symbols(self) -> list:
        return list(self._store.keys())


class InMemoryNotificationAdapter(NotificationPort):
    """インメモリ通知アダプター（テスト用）"""

    def __init__(self) -> None:
        self.sent_messages: list[dict] = []
        self.sent_alerts: list[dict] = []
        self.should_fail: bool = False

    def send_message(self, message: str, webhook_url: Optional[str] = None) -> bool:
        if self.should_fail:
            return False
        self.sent_messages.append({"message": message, "webhook_url": webhook_url})
        return True

    def send_alert(self, title: str, message: str, level: AlertLevel = AlertLevel.INFO) -> bool:
        if self.should_fail:
            return False
        self.sent_alerts.append({"title": title, "message": message, "level": level})
        return True


class NullNotificationAdapter(NotificationPort):
    """何も送信しない通知アダプター（テスト・無効化用）"""

    def send_message(self, message: str, webhook_url: Optional[str] = None) -> bool:
        return True

    def send_alert(self, title: str, message: str, level: AlertLevel = AlertLevel.INFO) -> bool:
        return True


class InMemoryMarketDataAdapter(MarketDataPort):
    """インメモリ市場データアダプター（テスト用）"""

    def __init__(self) -> None:
        self._stock_data: dict[tuple[str, str], pd.DataFrame] = {}
        self._forex_data: dict[str, pd.DataFrame] = {}
        self._ohlcv_data: dict[str, pd.DataFrame] = {}
        self._raw_ohlcv_data: dict[str, pd.DataFrame] = {}
        self._latest_prices: dict[str, float] = {}

    def set_stock_data(self, symbol: str, market: str, df: pd.DataFrame) -> None:
        self._stock_data[(symbol, market)] = df

    def set_forex_data(self, pair: str, df: pd.DataFrame) -> None:
        self._forex_data[pair] = df

    def set_ohlcv_data(
        self, symbol: str, df: pd.DataFrame, raw: Optional[pd.DataFrame] = None
    ) -> None:
        """足を仕込む。raw は配当で調整しない足で、渡さなければどちらの読みにも df を返す"""
        self._ohlcv_data[symbol] = df
        self._raw_ohlcv_data[symbol] = df if raw is None else raw

    def set_latest_price(self, symbol: str, price: float) -> None:
        self._latest_prices[symbol] = price

    def get_stock_data(
        self,
        symbol: str,
        market: str,
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        return self._stock_data.get((symbol, market), pd.DataFrame())

    def get_forex_data(
        self,
        pair: str,
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        return self._forex_data.get(pair, pd.DataFrame())

    def get_ohlcv(self, symbol: str, period: str, auto_adjust: bool = True) -> pd.DataFrame:
        if not auto_adjust and symbol in self._raw_ohlcv_data:
            return self._raw_ohlcv_data[symbol]
        return self._ohlcv_data.get(symbol, pd.DataFrame())

    def get_latest_price(self, symbol: str) -> float:
        return self._latest_prices.get(symbol, 0.0)


class InMemoryBrokerAdapter(BrokerPort):
    """インメモリブローカーアダプター（テスト用）"""

    broker_name = "in_memory"

    def __init__(self, initial_balance: float = 1_000_000.0) -> None:
        self._balance = initial_balance
        self._positions: list[dict[str, Any]] = []
        self._orders: list[dict[str, Any]] = []

    def get_token(self) -> str:
        return "test_token"

    def send_order(
        self,
        symbol: str,
        side: int,
        qty: int,
        price: float = 0.0,
        order_type: int = 10,
    ) -> dict[str, Any]:
        order_id = f"order_{len(self._orders) + 1}"
        self._orders.append({"order_id": order_id, "symbol": symbol, "side": side, "qty": qty})
        return {"order_id": order_id, "status": "accepted", "message": ""}

    def cancel_order(self, order_id: str) -> dict[str, Any]:
        return {"order_id": order_id, "status": "cancelled", "message": ""}

    def get_positions(self) -> list[dict[str, Any]]:
        return self._positions

    def get_balance(self) -> float:
        return self._balance

    def get_orders(self) -> list[dict[str, Any]]:
        return self._orders


class InMemoryOrderRunSink(OrderRunSink):
    """インメモリ発注サマリー Sink（テスト用）"""

    def __init__(self) -> None:
        self.saved: list[OrderRunSummary] = []

    def save(self, summary: OrderRunSummary) -> None:
        self.saved.append(summary)


class InMemoryTradeDiffSink(TradeDiffSink):
    """インメモリ約定乖離 Sink（テスト用）"""

    def __init__(self) -> None:
        self.recorded: list[TradeDiffRecord] = []

    def record(self, record: TradeDiffRecord) -> None:
        self.recorded.append(record)


class InMemoryAnalyticsQuery(AnalyticsQuery):
    """インメモリ読み取りクエリ（テスト用）。

    コンストラクタで返り値を仕込む。仕込まない場合はゼロ値を返す。
    """

    _EMPTY_PAPER_REAL_DIFF: dict = {
        "tracked_count": 0,
        "paper_filled_count": 0,
        "comparable_count": 0,
        "avg_paper_slippage": 0.0,
        "avg_real_slippage": 0.0,
        "avg_abs_price_diff": 0.0,
        "avg_abs_diff_ratio": 0.0,
        "max_abs_price_diff": 0.0,
    }

    def __init__(
        self,
        paper_real_diff: Optional[dict] = None,
        drift: Optional[pd.DataFrame] = None,
        accuracy: Optional[pd.DataFrame] = None,
        weekly_snapshots: Optional[pd.DataFrame] = None,
    ) -> None:
        self._paper_real_diff = (
            paper_real_diff if paper_real_diff is not None else dict(self._EMPTY_PAPER_REAL_DIFF)
        )
        self._drift = drift if drift is not None else pd.DataFrame()
        self._accuracy = accuracy if accuracy is not None else pd.DataFrame()
        self._weekly_snapshots = (
            weekly_snapshots if weekly_snapshots is not None else pd.DataFrame()
        )
        # 呼ばれたメソッド名と引数を順に残す（入口が正しい引数で問い合わせたかの検証用）
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def paper_real_diff_summary(self, recent_days: int = 7) -> dict:
        self.calls.append(("paper_real_diff_summary", {"recent_days": recent_days}))
        return self._paper_real_diff

    def drift_summary(
        self,
        horizon: int = 1,
        recent_n: int = 30,
        model_name: str = "production",
        raise_on_error: bool = False,
        since: Optional[datetime] = None,
    ) -> pd.DataFrame:
        args: dict[str, Any] = {"horizon": horizon, "recent_n": recent_n}
        if since is not None:
            args["since"] = since
        self.calls.append(("drift_summary", args))
        return self._drift.copy()

    def prediction_accuracy(
        self,
        market: Optional[str] = None,
        symbol: Optional[str] = None,
        horizon: int = 1,
        limit: int = 500,
        raise_on_error: bool = False,
    ) -> pd.DataFrame:
        self.calls.append(
            (
                "prediction_accuracy",
                {"market": market, "symbol": symbol, "horizon": horizon, "limit": limit},
            )
        )
        return self._accuracy.copy()

    def weekly_accuracy_snapshots(self, n_weeks: int = 4) -> pd.DataFrame:
        self.calls.append(("weekly_accuracy_snapshots", {"n_weeks": n_weeks}))
        return self._weekly_snapshots.copy()


class InMemoryTextReviewPort(TextReviewPort):
    """インメモリ LLM レビューポート（テスト用）。

    responses を先頭から順に返す（使い切ったら最後の要素を返し続ける）。
    error を渡すと complete() がそれを送出する。受け取った引数は calls に残る。
    """

    def __init__(
        self, responses: Optional[list[str]] = None, error: Optional[Exception] = None
    ) -> None:
        self._responses = list(responses) if responses else [""]
        self._error = error
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        *,
        system: str,
        user: str,
        model: str,
        max_tokens: int,
        schema: Optional[dict] = None,
    ) -> str:
        self.calls.append(
            {
                "system": system,
                "user": user,
                "model": model,
                "max_tokens": max_tokens,
                "schema": schema,
            }
        )
        if self._error is not None:
            raise self._error
        index = min(len(self.calls) - 1, len(self._responses) - 1)
        return self._responses[index]
