"""
トレーディングルールの基底プロトコル

各ルールはこのプロトコルを実装し、OHLCV+テクニカル指標 DataFrame から
シグナル Series (1=buy, -1=sell, 0=hold) を生成する。

型の正本は src/domain/generated_rules.py の TradingRule で、ここは同じ名前で
import し直すだけである（#3506）。
"""

from src.domain.generated_rules import TradingRule as TradingRule  # noqa: F401
