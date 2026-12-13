"""見張りの間に本番が別の中身に替わったら、判定も戻しもせずに見張りを消すことのテスト（#3226）。

週次の昇格の後に見張りの解除の保存が落ちると、次の夜の見張りは昇格したばかりの production を
入れ替えの前の写しで上書きしうる。入れ替えた夜に本番の中身の印（sha256）を見張りに残し、
判定の前に今の本番と比べる。
"""

import json
import os
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest

from src.domain.types import SymbolTask
from src.orchestration.jobs import backtest_promotion_job as bj
from src.orchestration.jobs import backtest_promotion_watch as pw
from src.prediction.backtest_promotion import state as st
from src.prediction.types import BacktestPromotionState

_JST = timezone(timedelta(hours=9))


@pytest.fixture
def env(tmp_path, monkeypatch):
    """モデルと状態の置き場を tmp_path に向け、行と判定を差し替えて必ず戻すと決めさせる。"""
    models = tmp_path / "models"
    unified = models / "unified"
    unified.mkdir(parents=True)
    monkeypatch.setattr("src.utils.data_path_utils.get_models_dir", lambda: str(models))
    monkeypatch.setenv("STOCKFIXER_RESULTS_DIR", str(tmp_path / "results"))
    clock = iter(datetime(2026, 12, 1, 22, 0, tzinfo=_JST) + timedelta(hours=h) for h in range(50))
    monkeypatch.setattr(st, "now_jst", lambda: next(clock))
    monkeypatch.setattr(bj, "record_swapped_train_end", lambda cutoff: None)
    monkeypatch.setattr(pw, "load_target_symbols", lambda: [SymbolTask(market="jp", symbol="jp0")])
    monkeypatch.setattr(pw, "_scored_rows_since_swap", lambda watch: _rows())
    monkeypatch.setattr(pw, "with_base_market_day", lambda rows: rows)
    monkeypatch.setattr(pw, "baseline_metrics", lambda rows: {"rank_corr": -0.1})
    monkeypatch.setattr(
        pw,
        "measure_old_production",
        lambda backups, rows: {"old": {}, "new": {}, "n_compared": 5, "reason": None},
    )
    monkeypatch.setattr(
        pw,
        "judge_rollback",
        lambda *a: MagicMock(rollback=True, triggered=["悪い"], old_is_better=True),
    )
    return unified


def _rows():
    import pandas as pd

    return pd.DataFrame(
        {
            "market": ["jp"] * 5,
            "symbol": ["jp0"] * 5,
            "_day": [f"2026-12-0{d}" for d in range(1, 6)],
        }
    )


def _write(path, data: bytes) -> None:
    with open(path, "wb") as f:
        f.write(data)


def _read(path) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def _swapped_state(unified) -> BacktestPromotionState:
    """旧モデルを本番に置き、_swap で候補と入れ替えた見張りの状態を保存して返す。"""
    for prod, cand in zip(st.SWAP_PRODUCTION_NAMES, st.CANDIDATE_NAMES):
        _write(unified / f"{prod}.joblib", f"old {prod}".encode())
        _write(unified / f"{cand}.joblib", f"new {prod}".encode())
    state = BacktestPromotionState(last_evaluated_version="v1")
    evaluation = MagicMock(candidate={}, production={})
    bj._swap(state, {"cutoff": "2026-11-01"}, evaluation, "v1")
    st.save_state(state)
    return state


def test_swap_records_production_digest(env):
    state = _swapped_state(env)
    assert state.watch is not None
    digests = state.watch["production_sha256"]
    assert set(digests) == set(st.SWAP_PRODUCTION_NAMES)
    assert st.production_matches_digests(digests) is True


def test_replaced_production_is_not_restored(env, monkeypatch):
    unified = env
    _swapped_state(unified)
    # 週次の昇格が本番を替え、見張りの解除の保存だけが落ちた
    for prod in st.SWAP_PRODUCTION_NAMES:
        _write(unified / f"{prod}.joblib", f"promoted {prod}".encode())
    before = sorted(os.listdir(unified))
    restore = MagicMock(side_effect=st.restore_backups)
    monkeypatch.setattr(pw, "restore_backups", restore)
    result: dict = {}

    pw._check_watch(st.load_state(), result)

    restore.assert_not_called()
    assert sorted(os.listdir(unified)) == before
    for prod in st.SWAP_PRODUCTION_NAMES:
        assert _read(unified / f"{prod}.joblib") == f"promoted {prod}".encode()
    saved = st.load_state()
    assert saved.watch is None
    assert saved.rolled_back_versions == []
    assert result["watch"]["production_replaced"] is True
    assert result["watch"]["judged"] is False
    assert result["watch"]["note"]


def test_candidate_still_in_production_is_judged_and_restored(env, monkeypatch):
    unified = env
    state = _swapped_state(unified)
    restore = MagicMock(side_effect=st.restore_backups)
    monkeypatch.setattr(pw, "restore_backups", restore)
    result: dict = {}

    pw._check_watch(st.load_state(), result)

    restore.assert_called_once_with(state.watch["backups"])
    for prod in st.SWAP_PRODUCTION_NAMES:
        assert _read(unified / f"{prod}.joblib") == f"old {prod}".encode()
    assert result["watch"]["judged"] is True
    assert result["watch"]["rolled_back"] is True
    assert result["watch"].get("production_replaced") is not True
    assert st.load_state().watch is None
    assert st.load_state().rolled_back_versions == ["v1"]


def test_already_restored_with_digest_still_counts_rollback(env, monkeypatch):
    """戻した後に保存だけ落ちた夜（#3212）は、印と合わなくても今までどおり戻し済みに数える。"""
    unified = env
    state = _swapped_state(unified)
    st.restore_backups(state.watch["backups"])
    restore = MagicMock(side_effect=st.restore_backups)
    monkeypatch.setattr(pw, "restore_backups", restore)
    result: dict = {}

    pw._check_watch(st.load_state(), result)

    restore.assert_not_called()
    assert result["watch"]["already_restored"] is True
    assert st.load_state().rolled_back_versions == ["v1"]


def test_old_state_without_digest_is_judged_as_before(env, monkeypatch, tmp_path):
    unified = env
    state = _swapped_state(unified)
    watch = dict(state.watch)
    watch.pop("production_sha256")
    path = tmp_path / "results" / "backtest_promotion" / "state.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["watch"] = watch
    path.write_text(json.dumps(data), encoding="utf-8")
    for prod in st.SWAP_PRODUCTION_NAMES:
        _write(unified / f"{prod}.joblib", f"promoted {prod}".encode())
    restore = MagicMock(side_effect=st.restore_backups)
    monkeypatch.setattr(pw, "restore_backups", restore)
    result: dict = {}

    pw._check_watch(st.load_state(), result)

    restore.assert_called_once_with(watch["backups"])
    assert result["watch"]["judged"] is True
    assert st.load_state().watch is None


def test_production_matches_digests_missing_file_is_false(env):
    unified = env
    state = _swapped_state(unified)
    digests = state.watch["production_sha256"]
    os.remove(unified / "UnifiedStockLightGBM.joblib")
    assert st.production_matches_digests(digests) is False
    assert st.production_matches_digests({}) is False
