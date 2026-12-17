"""Claude生成ルールの共有レジストリ（shared kernel）。

人間がレビュー・マージしたPRがここに1エントリを追加する。backtest/rules/technical.py
の ALL_RULES（週次ルール評価対象）と rule_engine/pipeline.py の _RULE_INSTANCES
（本番日次シグナル生成）の両方がこのレジストリを合成して参照することで、「PRマージ＝
バックテストと本番の両方に同じコードが反映される」ことを保証する。

backtest BC と rule_engine BC は import-linter の BC independence contract
（python/.importlinter）により相互import禁止のため、両者から見て中立な domain/
（shared kernel）にこのレジストリを置く。

新規ルールを追加する場合は、このファイルへの1エントリ追加のみで完結させる。
個々のルールクラス定義は python/src/rule_engine/rules/generated/ 配下に置く。

ルールの型 TradingRule の Protocol もここが正本である（#3506）。backtest/rules/base.py と
rule_engine/ports.py は同じ名前で import し直すだけにし、片方だけ形を変えてずれるのを防ぐ。
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import pandas as pd


@runtime_checkable
class TradingRule(Protocol):
    """ルールベースのシグナル生成プロトコル（週次のルール評価と本番の日次シグナルで共有）。"""

    name: str
    description: str

    def generate_signal(self, df: pd.DataFrame) -> pd.Series:
        """OHLCV + テクニカル指標 DataFrame からシグナルを生成する。

        Args:
            df: Open/High/Low/Close/Volume + テクニカル指標列を含む DataFrame
                （add_technical_indicators 適用済みを想定）

        Returns:
            pd.Series: 1=buy, -1=sell, 0=hold（インデックスは df と同じ）
        """
        ...


GeneratedRule = TradingRule


GENERATED_RULES: dict[str, GeneratedRule] = {}
