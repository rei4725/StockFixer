"""ルールの発注の1回の途中の状態の入れ物（#3873 で rule_execution.py から移した）。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from src.trading.brokers.base import BrokerBase
from src.trading.execution.gate_record import RuleGateRecord
from src.trading.execution.pending import PendingExits
from src.trading.risk_manager import RiskManager


@dataclass
class _RuleRun:
    """1回のルールの発注の途中の状態。段の関数が順に読み書きする（#3812）。"""

    broker: BrokerBase
    risk: RiskManager
    market: str
    lot: int
    record: RuleGateRecord
    positions: list[dict[str, Any]]
    held_symbols: set[str]
    held_or_pending: set[str]
    budget_per_trade: float | None
    market_data_port: Any
    allow_new_buys: bool
    short_codes: set[str] = field(default_factory=set)
    sector_allowed: set[str] = field(default_factory=set)
    buys_allowed: bool = False
    position_count: int = 0
    buy_orders_this_run: int = 0
    buy_step_error: Exception | None = None
    buy_orders: int = 0
    sell_orders: int = 0
    skipped: int = 0
    errors: int = 0
    skip_reasons: Counter[str] = field(default_factory=Counter)
    pending_skipped: list[str] = field(default_factory=list)
    # 同じ回に全株の売りを出した保有の銘柄コード（相関ゲートで数えない、#2752）
    exited: set[str] = field(default_factory=set)
    # 回の初めに読んだ約定待ちの決済（相関ゲートで成行の売りの保有を外す、#3836）
    pending: PendingExits | None = None
    # 相関ゲートに渡した残る保有と、この回に買った銘柄。候補ごとの測り直しに使う（#3845）
    corr_kept: list[str] = field(default_factory=list)
