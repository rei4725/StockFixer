"""サンドボックスへ渡す parquet を書いて読み戻しても表が変わらないことのテスト（#3905）。

pyarrow 27 で書き手の既定が V2 のデータページに変わった。本体とサンドボックスの像の
版がデプロイの途中でずれても読めるよう、V1 と V2 のどちらのページも読めることを固定する。
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest
import scripts.sandbox_evaluate_rule as sandbox_script

from src.backtest import sandbox_executor


def _frame(tz: str | None = None) -> pd.DataFrame:
    """本番の表と同じく、日付の索引と、欠損を含む指標の列を持つ表。"""
    n = 300
    rng = np.random.default_rng(5)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    df = pd.DataFrame(
        {
            "Close": close,
            "Volume": rng.integers(1000, 50000, n),
            "Breakout": close > 100,
        },
        index=pd.bdate_range("2024-01-01", periods=n, tz=tz, name="Date"),
    )
    df["SMA_20"] = df["Close"].rolling(20).mean()
    return df


def _assert_same(loaded: pd.DataFrame, expected: pd.DataFrame) -> None:
    # 索引の freq は parquet に入らないため比べない。値は丸めずに比べる
    pd.testing.assert_frame_equal(loaded, expected, check_freq=False, check_exact=True)


@pytest.mark.parametrize("tz", [None, "Asia/Tokyo"])
def test_sandbox_reads_back_the_same_frame(monkeypatch, tmp_path, tz):
    """書く側（prepare_sandbox_data）と読む側（サンドボックスのスクリプト）を通しで確かめる。"""
    monkeypatch.setattr(sandbox_executor, "FACTORY_SANDBOX_SHARE_DIR", str(tmp_path))
    monkeypatch.setattr(sandbox_executor, "FACTORY_SANDBOX_SHARE_VOLUME", "vol_share")
    df = _frame(tz)

    data_dir, _ = sandbox_executor.prepare_sandbox_data({"7203": df}, [])
    loaded = sandbox_script._load_data_by_symbol(data_dir)

    assert list(loaded) == ["7203"]
    _assert_same(loaded["7203"], df)


@pytest.mark.parametrize("page_version", ["1.0", "2.0"])
def test_sandbox_reads_both_data_page_versions(tmp_path, page_version):
    df = _frame()
    df.to_parquet(os.path.join(tmp_path, "AAPL.parquet"), data_page_version=page_version)

    _assert_same(sandbox_script._load_data_by_symbol(str(tmp_path))["AAPL"], df)
