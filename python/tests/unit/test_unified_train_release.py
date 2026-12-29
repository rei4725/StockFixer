"""統合の学習の読み込みから並べ替えまでが、値を変えずに表2枚を同時に持たないことのテスト（#3918）。"""

import logging
import tracemalloc
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from src.market_data.technical import add_earnings_flag
from src.prediction import training_memory_release as release_module
from src.prediction import unified_frame
from src.prediction import unified_model_pipeline as ump
from src.prediction.unified_frame import take_rows
from src.prediction.unified_split import sort_by_date
from src.utils.db import _feature_table_buffer
from src.utils.db import stock_features as sf

_EXCLUDED = ["f003", "f010", "f070"]
_SYMBOLS = [("jp", "6758"), ("jp", "7203"), ("us", "AAPL"), ("us", "MSFT")]


def _source(n_per_symbol, n_features):
    """DB の行の順（market, symbol, row_num）の表。y・date が列の途中にあり、欠けも混ざる。"""
    rng = np.random.default_rng(3)
    n = n_per_symbol * len(_SYMBOLS)
    df = pd.DataFrame(
        rng.normal(size=(n, n_features)), columns=[f"f{i:03d}" for i in range(n_features)]
    )
    df.iloc[[0, 5, n - 1], 2] = np.nan
    df.iloc[9, 10] = np.nan
    df["Dividends_lag1"] = np.nan
    df["market_encoded"] = [int(m == "jp") for m, _ in _SYMBOLS for _ in range(n_per_symbol)]
    dates = list(pd.date_range("2024-01-01", periods=n_per_symbol, freq="B")) * len(_SYMBOLS)
    df.insert(0, "market", [m for m, _ in _SYMBOLS for _ in range(n_per_symbol)])
    df.insert(1, "symbol", [s for _, s in _SYMBOLS for _ in range(n_per_symbol)])
    df.insert(2, "row_num", list(range(n_per_symbol)) * len(_SYMBOLS))
    df.insert(3, "date", dates)
    df.insert(40, "y", rng.normal(size=n))
    df.loc[20, "y"] = np.nan
    return df


class _Connection:
    """サーバー側のカーソルの形だけをまねる接続。行は塊ごとに Python の値で作る。"""

    def __init__(self, source, counted):
        self.source = source
        self.counted = counted
        self.position = 0
        self.description = [SimpleNamespace(name=c) for c in source.columns]
        # 行の Python の値は先に1度だけ作る。tracemalloc の下で毎回作ると遅く、時間切れで揺れる（#3926）
        self.rows = list(source.itertuples(index=False, name=None))

    def transaction(self):
        return nullcontext()

    def cursor(self, name):
        self.position = 0
        return nullcontext(self)

    def execute(self, sql):
        return SimpleNamespace(fetchone=lambda: (self.counted,))

    def fetchmany(self, size):
        rows = self.rows[self.position : self.position + size]
        self.position += size
        return rows


def _old_load():
    """直す前の load_all_stock_features（比べる先）。"""
    frames = []
    with sf._db_connection() as con:
        with con.cursor(name="old") as cur:
            columns = [d.name for d in cur.description]
            while rows := cur.fetchmany(sf._LOAD_ALL_FETCH_ROWS):
                frames.append(sf._shrink_feature_chunk(pd.DataFrame(rows, columns=columns)))
    return pd.concat(frames, ignore_index=True)


def _setup(monkeypatch, source, counted=None, fetch_rows=70):
    con = _Connection(source, len(source) if counted is None else counted)

    @contextmanager
    def connection():
        yield con

    port = MagicMock()
    port.get_earnings_dates.side_effect = lambda market, symbol, **k: pd.DatetimeIndex(
        ["2024-02-01"] if market == "us" else []
    )
    port.add_earnings_flag.side_effect = add_earnings_flag
    monkeypatch.setattr(sf, "_db_connection", connection)
    monkeypatch.setattr(sf, "_LOAD_ALL_FETCH_ROWS", fetch_rows)
    monkeypatch.setattr(ump, "get_market_data_port", lambda: port)
    monkeypatch.setattr(ump, "load_excluded_features", lambda *a, **k: list(_EXCLUDED))


def _old_chain(cutoff=None, apply_saved_exclusions=True):
    """直す前の、読み込みから並べ替えまで。写しを捨てずに進む。"""
    df = _old_load()
    df = ump._mask_earnings_rows_for_unified(df)
    if cutoff is not None:
        next_day = df.groupby(["market", "symbol"], sort=False)["date"].shift(-1)
        df = df[(next_day < cutoff).to_numpy(dtype=bool)]
    X, y = ump.prepare_unified_features(df, apply_saved_exclusions=apply_saved_exclusions)
    dates = df["date"].loc[X.index]
    del df
    day = pd.Series(pd.to_datetime(dates.to_numpy(), errors="coerce"))
    order = day.sort_values(kind="stable", na_position="first").index.to_numpy()
    X = X.iloc[order].reset_index(drop=True)
    return X, y.iloc[order].reset_index(drop=True), day.iloc[order].reset_index(drop=True)


def _new_chain(mark=lambda stage: None):
    df = sf.load_all_stock_features()
    mark("load")
    df = ump._mask_earnings_rows_for_unified(df, release=True)
    mark("mask")
    X, y = ump.prepare_unified_features(df, release=True)
    mark("prepare")
    dates = df["date"].loc[X.index]
    del df
    result = sort_by_date(X, y, dates)
    mark("sort")
    return result


@pytest.mark.parametrize("counted", [None, 0, 100, 1000])
def test_load_returns_same_table_as_concat(monkeypatch, counted):
    """数えた行の数が多くても少なくても、塊をつないだ表と値・型・列の順が同じ。"""
    _setup(monkeypatch, _source(60, 150), counted=counted)
    pd.testing.assert_frame_equal(
        sf.load_all_stock_features(), _old_load(), check_exact=True, check_index_type="exact"
    )


def test_training_input_is_same_as_before(monkeypatch):
    _setup(monkeypatch, _source(60, 150))
    old_X, old_y, old_day = _old_chain()
    new_X, new_y, new_day = _new_chain()
    pd.testing.assert_frame_equal(new_X, old_X, check_exact=True, check_index_type="exact")
    pd.testing.assert_series_equal(new_y, old_y, check_exact=True, check_index_type="exact")
    pd.testing.assert_series_equal(new_day, old_day, check_exact=True)
    assert 0 < len(new_X) < 240


def test_model_receives_same_x_and_y_as_before(monkeypatch, tmp_path):
    """train_unified_model を通して、モデルに渡る X・y・検証の行が直す前と同じ。"""
    _setup(monkeypatch, _source(500, 80), fetch_rows=333)
    old_train_X, old_train_y, old_eval = ump._split_train_val_by_date(*_old_chain())
    model = MagicMock()
    manager = MagicMock()
    manager.create_model.return_value = model
    monkeypatch.setattr("src.prediction.manager.ModelManager", lambda **k: manager)
    monkeypatch.setattr(ump, "check_unified_training", lambda *a: None)

    ump.train_unified_model(save_dir=str(tmp_path), save_selection=False)

    X, y = model.train.call_args.args
    [(X_val, y_val)] = model.train.call_args.kwargs["eval_set"]
    pd.testing.assert_frame_equal(X, old_train_X, check_exact=True)
    pd.testing.assert_series_equal(y, old_train_y, check_exact=True)
    pd.testing.assert_frame_equal(X_val, old_eval[0][0], check_exact=True)
    pd.testing.assert_series_equal(y_val, old_eval[0][1], check_exact=True)


def _peak(func):
    tracemalloc.start()
    try:
        func()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_peak_from_load_to_sort_is_near_one_table(monkeypatch):
    """tracemalloc は np.empty の、まだ書いていない（OS が渡していない）分も数える。

    X を作る段だけは、列を捨てる前ごとに、まだ書いていない分を引いた量を見る。
    """
    n_features = 256
    source = _source(1000, n_features)
    _setup(monkeypatch, source, fetch_rows=400)
    # 列の数を本番より減らした分、まとまりの列の数も減らして割合を近づける
    monkeypatch.setattr(unified_frame, "_VALID_CHUNK_COLUMNS", 16)
    monkeypatch.setattr(_feature_table_buffer, "_BLOCK_COLUMNS", 16)
    table = len(source) * n_features * 4
    peaks, held = {}, []

    def mark(stage):
        peaks[stage] = tracemalloc.get_traced_memory()[1]
        tracemalloc.reset_peak()

    real_release = unified_frame.release_columns
    written = 0

    def spy(df, names):
        nonlocal written
        if "mask" in peaks:  # mask を終えた後、つまり X を作る段だけ
            written += len(names)
            unwritten = (n_features + 1 - len(_EXCLUDED) - written) * len(df) * 4
            held.append(tracemalloc.get_traced_memory()[0] - unwritten)
        real_release(df, names)

    old = _peak(_old_chain)
    monkeypatch.setattr(unified_frame, "release_columns", spy)
    _peak(lambda: _new_chain(mark))
    print(f"load-sort: 表 {table} 直す前 {old} 直した後 {peaks} X を作る段の実の量 {held}")
    assert old > table * 1.9
    assert len(held) == 16
    # 模型では文字の列などの固定分が大きい
    assert max(peaks["mask"], peaks["sort"], *held) < table * 1.6


def test_buffer_peak_is_near_one_table_while_concat_needs_two():
    """読み込みの塊を溜めて1枚にする部分。塊の Python の値は、模型では大きすぎるので除いて測る。"""
    n_chunks, rows, cols = 50, 200, 256
    names = [f"f{i:03d}" for i in range(cols)]
    table = n_chunks * rows * cols * 4

    def chunks():
        for i in range(n_chunks):
            yield pd.DataFrame(np.full((rows, cols), i, dtype="float32"), columns=names)

    def buffered():
        buffer = None
        for chunk in chunks():
            chunk["y"] = 1.0
            buffer = buffer or _feature_table_buffer.FeatureTableBuffer(chunk, n_chunks * rows)
            buffer.append(chunk)
        assert len(buffer.to_frame()) == n_chunks * rows

    old = _peak(lambda: pd.concat(list(chunks()), ignore_index=True))
    new = _peak(buffered)
    print(f"buffer: 表 {table} 直す前 {old} 直した後 {new}")
    assert old > table * 1.9
    assert new < table * 1.2


@pytest.mark.parametrize("n_columns", [0, 1, 64, 130])
def test_take_rows_release_matches_iloc_and_empties_source(n_columns):
    df = pd.DataFrame(np.arange(5 * n_columns, dtype="float32").reshape(5, n_columns))
    positions = np.array([3, 0, 4])
    expected = df.iloc[positions].copy()
    result = take_rows(df, positions, release=True)
    pd.testing.assert_frame_equal(result, expected, check_exact=True)
    assert len(df.columns) == 0


@pytest.mark.parametrize("release", [False, True])
@pytest.mark.parametrize("cutoff", ["2024-03-01", "2023-01-01"])  # 後のほうは残る行が0件
def test_drop_rows_reaching_cutoff_matches_boolean_selection(release, cutoff):
    """値・型・列の順・index が、直す前の df[残す行] と同じ。既定では渡した表も変わらない。"""
    df = _source(60, 150).sample(frac=1, random_state=1)  # index も行の順も飛び飛びにする
    before = df.copy()
    # どの銘柄も同じ日付を持つので、締め日の直前の日より前の行が残る
    last_day = df.loc[df["date"] < cutoff, "date"].max()
    expected = before[(before["date"] < last_day).to_numpy()]

    result = ump.drop_rows_reaching_cutoff(df, pd.Timestamp(cutoff), release=release)

    pd.testing.assert_frame_equal(result, expected, check_exact=True, check_index_type="exact")
    assert (len(result) > 0) == (cutoff == "2024-03-01")
    if release:
        assert len(df.columns) == 0
    else:
        pd.testing.assert_frame_equal(df, before, check_exact=True, check_index_type="exact")


def _setup_training(monkeypatch):
    """train_unified_model を模型の表で通す。返す一覧に、読み込みが渡した表が入る。"""
    _setup(monkeypatch, _source(500, 80), fetch_rows=333)
    model = MagicMock()
    manager = MagicMock()
    manager.create_model.return_value = model
    monkeypatch.setattr("src.prediction.manager.ModelManager", lambda **k: manager)
    monkeypatch.setattr(ump, "check_unified_training", lambda *a: None)
    loaded = []
    real_load = ump.load_all_stock_data

    def load():
        loaded.append(real_load())
        return loaded[-1]

    monkeypatch.setattr(ump, "load_all_stock_data", load)
    return model, loaded


def test_model_receives_same_x_and_y_with_cutoff(monkeypatch, tmp_path, caplog):
    """夜間の候補の学習の道。モデルに渡る X・y が直す前と同じで、読み込んだ表は手放している。"""
    cutoff = pd.Timestamp("2025-08-01")  # 検証を分けられる 1500 行より多く残る日
    model, loaded = _setup_training(monkeypatch)
    old_train_X, old_train_y, old_eval = ump._split_train_val_by_date(*_old_chain(cutoff, False))

    with caplog.at_level(logging.INFO, logger="src.prediction.training_memory_log"):
        ump.train_unified_model(
            save_dir=str(tmp_path),
            train_end_date=cutoff,
            apply_saved_exclusions=False,
            save_selection=False,
        )

    X, y = model.train.call_args.args
    [(X_val, y_val)] = model.train.call_args.kwargs["eval_set"]
    pd.testing.assert_frame_equal(X, old_train_X, check_exact=True)
    pd.testing.assert_series_equal(y, old_train_y, check_exact=True)
    pd.testing.assert_frame_equal(X_val, old_eval[0][0], check_exact=True)
    pd.testing.assert_series_equal(y_val, old_eval[0][1], check_exact=True)
    assert [len(df.columns) for df in loaded] == [0]
    assert "stage=cutoff_done_before_release" in caplog.text
    assert "stage=cutoff_done_after_release" in caplog.text


def test_cutoff_before_all_rows_still_raises(monkeypatch, tmp_path):
    model, _ = _setup_training(monkeypatch)
    with pytest.raises(RuntimeError, match="締め日より前の行が無い"):
        ump.train_unified_model(save_dir=str(tmp_path), train_end_date=pd.Timestamp("2023-01-01"))
    model.train.assert_not_called()


def test_peak_of_cutoff_drop_is_near_one_table(monkeypatch):
    """締め日の行を落とす段の量。読み込みと決算の前後の行を除く段を通した表で測る。"""
    n_features = 256
    source = _source(1000, n_features)
    _setup(monkeypatch, source, fetch_rows=400)
    monkeypatch.setattr(unified_frame, "_VALID_CHUNK_COLUMNS", 16)
    monkeypatch.setattr(_feature_table_buffer, "_BLOCK_COLUMNS", 16)
    table = len(source) * n_features * 4

    def drop(release):
        df = ump._mask_earnings_rows_for_unified(sf.load_all_stock_features(), release=True)
        tracemalloc.reset_peak()
        kept = ump.drop_rows_reaching_cutoff(df, pd.Timestamp("2027-10-01"), release=release)
        assert len(kept) > len(source) * 0.9

    old = _peak(lambda: drop(False))
    new = _peak(lambda: drop(True))
    print(f"cutoff: 表 {table} 直す前 {old} 直した後 {new}")
    assert old > table * 1.9
    assert new < table * 1.6


def test_sort_by_date_keeps_input_when_already_sorted():
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0]}, index=[5, 7, 9])
    dates = pd.Series([pd.NaT, "2026-01-01", "2026-01-01"], index=X.index)
    X_s, y_s, day = sort_by_date(X, pd.Series([1, 2, 3], index=X.index), dates)
    assert list(X_s["a"]) == [1.0, 2.0, 3.0]
    assert list(X_s.index) == list(y_s.index) == list(day.index) == [0, 1, 2]


def test_release_logs_before_and_after(monkeypatch, caplog):
    called = []
    monkeypatch.setattr(release_module, "_malloc_trim", lambda: called.append(1))
    with caplog.at_level(logging.INFO, logger="src.prediction.training_memory_log"):
        release_module.release_training_memory("load_start")
    assert called == [1]
    assert "stage=load_start_before_release" in caplog.text
    assert "stage=load_start_after_release" in caplog.text


def test_release_failure_does_not_stop_training(monkeypatch, caplog):
    monkeypatch.setattr(release_module, "_malloc_trim", MagicMock(side_effect=OSError("libc")))
    with caplog.at_level(logging.INFO):
        release_module.release_training_memory("load_done")
    assert "OS へ返せず" in caplog.text
    assert "stage=load_done_after_release" in caplog.text


def test_malloc_trim_only_on_linux(monkeypatch):
    cdll = MagicMock()
    monkeypatch.setattr(release_module.ctypes, "CDLL", cdll)
    monkeypatch.setattr(release_module.sys, "platform", "win32")
    release_module._malloc_trim()
    cdll.assert_not_called()
    monkeypatch.setattr(release_module.sys, "platform", "linux")
    release_module._malloc_trim()
    cdll.return_value.malloc_trim.assert_called_once_with(0)
