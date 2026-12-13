"""見張りで戻すと判定したとき、本番がもう写しと同じ中身なら戻しを流さないことのテスト（#3212）。

戻しの後に状態を保存できなかった夜の次の夜は、同じ見張りで同じ判定になる。そのとき本番は
もう旧モデルなので、もう一度 restore_backups を流すと中身の変わらない本番の写しができ、
current_production_changed_at が動いて影の比べ・昇格ゲート・ドリフトの窓が切られる。
"""

import os
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest

from src.domain.types import SymbolTask
from src.orchestration.jobs import backtest_promotion_watch as pw
from src.prediction import challenger_window as cw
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
    # 写しを作るたびに1時間進む時計（2回目の戻しの写しが変わり目を動かすのを見えるようにする）
    clock = iter(datetime(2026, 12, 1, 22, 0, tzinfo=_JST) + timedelta(hours=h) for h in range(50))
    monkeypatch.setattr(st, "now_jst", lambda: next(clock))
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


def _swap(unified) -> list[str]:
    """旧モデルを本番に置き、候補と入れ替えて写しを返す。"""
    for prod, cand in zip(st.SWAP_PRODUCTION_NAMES, st.CANDIDATE_NAMES):
        _write(unified / f"{prod}.joblib", f"old {prod}".encode())
        _write(unified / f"{cand}.joblib", f"new {prod}".encode())
    return st.swap_in_candidate()


def _state(backups: list[str]) -> BacktestPromotionState:
    return BacktestPromotionState(
        last_evaluated_version="v1",
        watch={
            "version": "v1",
            "swapped_at": "2026-11-30T22:30:00+09:00",
            "swap_date": "2026-11-30",
            "backups": backups,
            "backtest_candidate": {},
        },
    )


def test_same_content_does_not_restore_again(env, monkeypatch):
    unified = env
    backups = _swap(unified)
    st.restore_backups(backups)  # 前の夜に戻し済み（保存だけ落ちた）
    before = sorted(os.listdir(unified))
    changed_before = cw.current_production_changed_at()
    restore = MagicMock(side_effect=st.restore_backups)
    monkeypatch.setattr(pw, "restore_backups", restore)
    state = _state(backups)
    result: dict = {}

    pw._check_watch(state, result)

    restore.assert_not_called()
    assert sorted(os.listdir(unified)) == before
    assert cw.current_production_changed_at() == changed_before
    assert result["watch"]["rolled_back"] is True
    assert result["watch"]["already_restored"] is True
    assert st.load_state().watch is None
    assert st.load_state().rolled_back_versions == ["v1"]


def test_different_content_restores_and_backs_up(env, monkeypatch):
    unified = env
    backups = _swap(unified)
    before = set(os.listdir(unified))
    restore = MagicMock(side_effect=st.restore_backups)
    monkeypatch.setattr(pw, "restore_backups", restore)
    result: dict = {}

    pw._check_watch(_state(backups), result)

    restore.assert_called_once_with(backups)
    added = set(os.listdir(unified)) - before
    assert len(added) == 2  # 戻す前の本番（候補の中身）の写し
    for prod in st.SWAP_PRODUCTION_NAMES:
        assert _read(unified / f"{prod}.joblib") == f"old {prod}".encode()
    assert result["watch"]["rolled_back"] is True
    assert result["watch"].get("already_restored") is not True
    assert st.load_state().watch is None


def test_save_failure_then_next_night_clears_watch(env, monkeypatch):
    unified = env
    backups = _swap(unified)
    state = _state(backups)
    st.save_state(state)
    real_save = st.save_state
    monkeypatch.setattr(pw, "save_state", MagicMock(side_effect=OSError("disk full")))

    with pytest.raises(OSError):
        pw._check_watch(state, {})
    assert st.load_state().watch is not None  # 見張りは残る
    after_first = sorted(os.listdir(unified))
    changed_first = cw.current_production_changed_at()

    monkeypatch.setattr(pw, "save_state", real_save)
    restore = MagicMock(side_effect=st.restore_backups)
    monkeypatch.setattr(pw, "restore_backups", restore)
    result: dict = {}
    pw._check_watch(st.load_state(), result)

    restore.assert_not_called()
    assert sorted(os.listdir(unified)) == after_first
    assert cw.current_production_changed_at() == changed_first
    assert st.load_state().watch is None
    assert st.load_state().rolled_back_versions == ["v1"]


def test_production_matches_backups_missing_production_is_false(env):
    unified = env
    backups = _swap(unified)
    st.restore_backups(backups)
    assert st.production_matches_backups(backups) is True
    os.remove(unified / "UnifiedStockLightGBM.joblib")
    assert st.production_matches_backups(backups) is False
    assert st.production_matches_backups([]) is False
