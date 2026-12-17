"""Claude 生成ルールのサンドボックス評価にも助走を効かせることのテスト（#3505）。

組み込みの仮説は #3493 で助走込みの表からシグナルを作るようになった。サンドボックスの
道も、助走込みの表と評価の始まりを窓のファイルで受け取り、evaluate_hypothesis に
eval_start を渡す。評価の始まりの無い古い形の窓のファイルは従来どおり読む。
"""

from __future__ import annotations

import json
import unittest.mock

import numpy as np
import pandas as pd
import scripts.sandbox_evaluate_rule as sandbox_script

from src.backtest import sandbox_executor
from src.backtest.backtester import Backtester
from src.backtest.factory import _window_bounds

_EVAL_START = pd.Timestamp("2024-07-01")
_WINDOW = 40

# 自前で rolling を計算する生成ルール（Close が 40 日平均より上なら買い、下なら売り）。
# pytest の一時フォルダに書かれたこのファイルも isort --check . の対象になるため、
# import の後の空行を isort の並び（profile black）にそろえる
_SOURCE = (
    "import pandas as pd\n"
    "\n"
    "\n"
    "class OwnRollingRule:\n"
    "    name = 'own_rolling_rule'\n"
    "    description = 'test'\n"
    "\n"
    "    def generate_signal(self, df):\n"
    f"        ma = df['Close'].rolling({_WINDOW}).mean()\n"
    "        sig = pd.Series(0, index=df.index)\n"
    "        sig[df['Close'] > ma] = 1\n"
    "        sig[df['Close'] < ma] = -1\n"
    "        return sig\n"
)


def _expected_signal(df: pd.DataFrame) -> pd.Series:
    ma = df["Close"].rolling(_WINDOW).mean()
    sig = pd.Series(0, index=df.index)
    sig[df["Close"] > ma] = 1
    sig[df["Close"] < ma] = -1
    return sig


def _ohlcv(n: int = 400, seed: int = 3) -> pd.DataFrame:
    """助走（2024-01〜06）と評価（2024-07〜）を含む合成 OHLCV。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, n)))
    # 評価の始まりの日に、助走込みの 40 日平均より上にいるようにする
    close[dates >= _EVAL_START] *= 1.2
    return pd.DataFrame(
        {
            "Open": close * (1 + rng.normal(0, 0.003, n)),
            "High": close * (1 + abs(rng.normal(0, 0.006, n))),
            "Low": close * (1 - abs(rng.normal(0, 0.006, n))),
            "Close": close,
            "Volume": rng.integers(1000, 50000, n).astype(float),
        },
        index=dates,
    )


class _SimulateSpy:
    """Backtester.simulate_trading を包み、渡された表・シグナルと約定の表を集める。"""

    def __init__(self) -> None:
        self.calls: list[tuple[pd.DataFrame, pd.Series, pd.DataFrame]] = []
        self._orig = Backtester.simulate_trading

    def __call__(self, backtester, df, signal, *args, **kwargs):
        result_df, metrics = self._orig(backtester, df, signal, *args, **kwargs)
        self.calls.append((df, signal, result_df))
        return result_df, metrics

    def patch(self):
        return unittest.mock.patch.object(
            Backtester, "simulate_trading", autospec=True, side_effect=self
        )


def _argv(source_file, data_dir, windows_file) -> list[str]:
    return [
        "sandbox_evaluate_rule.py",
        "--source-file",
        str(source_file),
        "--class-name",
        "OwnRollingRule",
        "--rule-name",
        "own_rolling_rule",
        "--description",
        "test",
        "--market",
        "us",
        "--lookback-years",
        "2",
        "--data-dir",
        str(data_dir),
        "--windows-file",
        str(windows_file),
    ]


def _run_sandbox(monkeypatch, tmp_path, df, eval_start, windows) -> _SimulateSpy:
    """prepare_sandbox_data で入力を作り、サンドボックスのスクリプトで評価する。"""
    monkeypatch.setenv("STOCKFIXER_SANDBOX", "1")
    monkeypatch.setattr(sandbox_executor, "FACTORY_SANDBOX_SHARE_DIR", str(tmp_path))
    monkeypatch.setattr(sandbox_executor, "FACTORY_SANDBOX_SHARE_VOLUME", "vol_share")
    data_dir, windows_file = sandbox_executor.prepare_sandbox_data(
        {"AAA": df}, windows, eval_start=eval_start
    )
    source_file = tmp_path / "candidate.py"
    source_file.write_text(_SOURCE, encoding="utf-8")
    monkeypatch.setattr("sys.argv", _argv(source_file, data_dir, windows_file))

    spy = _SimulateSpy()
    with spy.patch():
        rc = sandbox_script.main()
    assert rc == 0
    return spy


def test_generated_rule_signal_uses_warmup_at_eval_start(monkeypatch, tmp_path, capsys):
    df = _ohlcv()
    expected = _expected_signal(df).loc[df.index >= _EVAL_START]
    trimmed_only = _expected_signal(df.loc[df.index >= _EVAL_START])
    # 題材の確かめ: 切った後の表で作ると、評価の始まりの日の値が違う
    assert trimmed_only.loc[_EVAL_START] != expected.loc[_EVAL_START]

    spy = _run_sandbox(monkeypatch, tmp_path, df, _EVAL_START, [])

    assert json.loads(capsys.readouterr().out.strip())["status"] == "ok"
    assert len(spy.calls) >= 1
    _, signal, _ = spy.calls[0]
    assert signal.loc[_EVAL_START] == expected.loc[_EVAL_START]
    # parquet の往復で index の freq は落ちるため、値と日付だけを比べる
    pd.testing.assert_series_equal(
        signal, expected, check_names=False, check_dtype=False, check_freq=False
    )


def test_generated_rule_trades_start_on_or_after_eval_start(monkeypatch, tmp_path):
    """助走の行は simulate_trading に渡さず、取引の数え始めは評価の始まり以後。"""
    df = _ohlcv()
    windows = _window_bounds("2024-07-01", "2025-07-01", 4)

    spy = _run_sandbox(monkeypatch, tmp_path, df, _EVAL_START, windows)

    assert len(spy.calls) >= 2
    traded = False
    for passed_df, signal, result_df in spy.calls:
        assert passed_df.index.min() >= _EVAL_START
        assert signal.index.equals(passed_df.index)
        if not result_df.empty:
            traded = True
            assert pd.Timestamp(result_df["date"].min()) >= _EVAL_START
    assert traded


def test_old_windows_file_without_eval_start_uses_whole_frame(monkeypatch, tmp_path):
    """評価の始まりの無い古い形の窓のファイル（窓の list だけ）は従来どおり読む。"""
    df = _ohlcv()
    spy = _run_sandbox(monkeypatch, tmp_path, df, None, [])

    passed_df, _, _ = spy.calls[0]
    assert passed_df.index.equals(df.index)


def test_prepare_sandbox_data_writes_eval_start(monkeypatch, tmp_path):
    monkeypatch.setattr(sandbox_executor, "FACTORY_SANDBOX_SHARE_DIR", str(tmp_path))
    monkeypatch.setattr(sandbox_executor, "FACTORY_SANDBOX_SHARE_VOLUME", "vol_share")
    windows = [(pd.Timestamp("2024-07-01"), pd.Timestamp("2024-10-01"))]

    _, with_start = sandbox_executor.prepare_sandbox_data({}, windows, eval_start=_EVAL_START)
    _, without_start = sandbox_executor.prepare_sandbox_data({}, windows)

    loaded, eval_start = sandbox_script._load_windows(with_start)
    assert loaded == windows
    assert eval_start == _EVAL_START
    loaded, eval_start = sandbox_script._load_windows(without_start)
    assert loaded == windows
    assert eval_start is None
