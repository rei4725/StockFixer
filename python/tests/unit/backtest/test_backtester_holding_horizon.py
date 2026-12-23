"""#2195: 保有の期限（足の数）に届いた買いを、紙と同じく次の足の始値で売る。

紙の 8:50 の買いは期限 1（翌営業日）の 8:50 にホライズン決済で成行で売られる
（orchestration/jobs/horizon_exit.py）。Backtester は holding_horizon を渡すと同じ持ち方にし、
渡さない呼び手（ルールのバックテストなど）は今のまま sig == -1 か期末まで持ち続ける。
"""

from __future__ import annotations

import inspect

import pandas as pd

from config.settings import LIMIT_ORDER_AVG_VOLUME_THRESHOLD
from src.backtest import walk_forward
from src.backtest.backtester import Backtester
from src.backtest.walk_forward import WalkForwardValidator
from src.domain.entry_horizon import (
    determine_entry_horizon,
    entry_horizon_for_one_day_prediction,
)

# 指値の判定が当たらない出来高（成行の約定）
_HIGH_VOLUME = LIMIT_ORDER_AVG_VOLUME_THRESHOLD * 2


def _bt(**kwargs) -> Backtester:
    params = dict(
        model_manager=None,
        signal_generator=None,
        data_loader=None,
        start_date=None,
        end_date=None,
        market="jp",
        symbol="7203",
        initial_cash=1_000_000,
        fee_rate=0.001,
        slippage=0.0,
        execution_lag=1,
        # 買いも翌足の始値の成行にし、決済の足と値段だけを見る（指値の判定は test_backtester_limit_fill）
        limit_order_fill=False,
    )
    params.update(kwargs)
    return Backtester(**params)


def _df(n: int = 8) -> pd.DataFrame:
    """始値と終値が足ごとに違う n 本の表（始値 = 1000 + 10*i、終値 = 始値 + 5）。"""
    opens = [1000.0 + 10 * i for i in range(n)]
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    return pd.DataFrame(
        {
            "Open": opens,
            "High": [o + 8 for o in opens],
            "Low": [o - 3 for o in opens],
            "Close": [o + 5 for o in opens],
            "Volume": [_HIGH_VOLUME] * n,
        },
        index=idx,
    )


def _always_buy(df: pd.DataFrame) -> pd.Series:
    return pd.Series([1] * len(df), index=df.index)


def test_horizon_1_sells_at_next_bar_open_while_signal_stays_buy():
    """期限 1 なら、sig が 1 のまま続いても買いは次の足の始値で売られる。"""
    df = _df()
    result, _ = _bt(holding_horizon=1).simulate_trading(df, _always_buy(df))

    first_buy = result[result["action"] == "buy"].iloc[0]
    first_sell = result[result["action"] == "sell"].iloc[0]
    buy_pos = df.index.get_loc(first_buy["date"])
    assert df.index.get_loc(first_sell["date"]) == buy_pos + 1
    assert first_sell["price"] == df["Open"].iloc[buy_pos + 1]
    assert first_sell["exit_reason"] == "horizon"


def test_horizon_1_has_more_round_trips_and_costs_than_no_horizon():
    """期限 1 の往復の数と費用は、期限なし（持ち続ける）より多い。"""
    df = _df()
    signal = _always_buy(df)
    _, held = _bt().simulate_trading(df, signal)
    _, horizon = _bt(holding_horizon=1).simulate_trading(df, signal)

    assert horizon["num_trades"] > held["num_trades"]
    assert horizon["cost_impact_cash"] > held["cost_impact_cash"]


def test_horizon_exit_waits_horizon_bars():
    """期限 3 なら、買った足から3本後の足の始値で売る。"""
    df = _df(10)
    result, _ = _bt(holding_horizon=3).simulate_trading(df, _always_buy(df))
    first_buy = result[result["action"] == "buy"].iloc[0]
    first_sell = result[result["action"] == "sell"].iloc[0]
    buy_pos = df.index.get_loc(first_buy["date"])
    assert df.index.get_loc(first_sell["date"]) == buy_pos + 3
    assert first_sell["price"] == df["Open"].iloc[buy_pos + 3]


def test_without_horizon_result_is_unchanged():
    """期限を渡さない呼び手は、今までどおり期末まで持ち続ける（ルールのバックテストの形）。"""
    df = _df()
    signal = _always_buy(df)
    default_result, default_metrics = _bt().simulate_trading(df, signal)
    none_result, none_metrics = _bt(holding_horizon=None).simulate_trading(df, signal)

    assert list(default_result["action"]) == ["buy", "final_sell"]
    assert "exit_reason" not in default_result.columns
    pd.testing.assert_frame_equal(default_result, none_result)
    assert default_metrics == none_metrics


def test_walk_forward_passes_same_horizon_as_850_order_path(monkeypatch):
    """Walk-Forward の Backtester には、8:50 の道と同じ determine_entry_horizon の期限が渡る。"""
    captured: dict = {}

    class _SpyBacktester:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def simulate_trading(self, df, signal, pred=None):
            return pd.DataFrame(), {}

    class _Model:
        def train(self, X, y):
            return None

        def predict(self, X):
            return [0.01] * len(X)

    class _Manager:
        def get_model(self, name):
            return _Model()

    class _Task:
        label_col = "label"

        def make_signal(self, pred):
            return (pred > 0).astype(int)

    import src.backtest.backtester as backtester_module

    monkeypatch.setattr(backtester_module, "Backtester", _SpyBacktester)
    wfv = WalkForwardValidator(
        market="jp", symbol="7203", model_manager=_Manager(), signal_generator=None
    )
    df = _df(6)
    df["feat"] = range(6)
    df["label"] = 0.01
    wfv._run_fold(df.iloc[:3], df.iloc[3:], "m", None, _Task())

    assert captured["holding_horizon"] == entry_horizon_for_one_day_prediction()
    # 今の日次の予想は1日先だけなので、8:50 の買いの期限と同じ 1 になる
    assert captured["holding_horizon"] == determine_entry_horizon({"diff_ratio": 0.02}) == 1
    assert "entry_horizon_for_one_day_prediction" in inspect.getsource(walk_forward)


def test_850_order_path_reads_domain_rule():
    """8:50 の道の _determine_entry_horizon は domain の決まりと同じ値を返す。"""
    from src.trading.execution import _determine_entry_horizon

    row = pd.Series({"diff_ratio": 0.01, "diff_ratio_3d": 0.05, "diff_ratio_5d": float("nan")})
    assert _determine_entry_horizon(row) == determine_entry_horizon(row) == 3
