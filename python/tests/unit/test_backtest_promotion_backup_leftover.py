"""
copy_with_backup の失敗の道で写しが残らず、本番の変わり目が動かないことのテスト（#3180）

モデルの置き場は tmp_path に向ける。本番の models/ には触らない。
"""

import os
import shutil

import pytest

from src.prediction.backtest_promotion import state as st
from src.prediction.challenger_window import _backup_changed_at, current_production_changed_at
from src.prediction.shadow_evaluation import _UNIFIED_PRODUCTION_NAMES

_OLD_MTIME = 1_700_000_000  # 2023-11-14。写しの名前の時刻（今）より前


@pytest.fixture
def unified(tmp_path, monkeypatch):
    models = tmp_path / "models"
    (models / "unified").mkdir(parents=True)
    monkeypatch.setattr("src.utils.data_path_utils.get_models_dir", lambda: str(models))
    return models / "unified"


def _write(path, data: bytes):
    with open(path, "wb") as f:
        f.write(data)


def _read(path) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def _make_models(unified):
    for prod, cand in zip(st.SWAP_PRODUCTION_NAMES, st.CANDIDATE_NAMES):
        _write(unified / f"{prod}.joblib", f"old {prod}".encode())
        os.utime(unified / f"{prod}.joblib", (_OLD_MTIME, _OLD_MTIME))
        _write(unified / f"{cand}.joblib", f"new {prod}".encode())
        # 候補の更新時刻は入れ替えで本番に移るので、写しの名前の時刻だけを測るよう古くする
        os.utime(unified / f"{cand}.joblib", (_OLD_MTIME, _OLD_MTIME))


def _backups(unified) -> list[str]:
    return sorted(
        name
        for name in os.listdir(unified)
        if _backup_changed_at(name, _UNIFIED_PRODUCTION_NAMES) is not None
    )


def test_second_copy_failure_keeps_changed_at(unified, monkeypatch):
    """2本目のコピーで落ちて戻したら、写しは残らず変わり目も落ちる前のまま"""
    _make_models(unified)
    before = current_production_changed_at()
    real_copy2 = shutil.copy2
    calls = {"n": 0}

    def _copy2(src, dst, *a, **k):
        if "_candidate" in os.path.basename(str(src)):
            calls["n"] += 1
            if calls["n"] == 2:
                raise OSError("disk full")
        return real_copy2(src, dst, *a, **k)

    monkeypatch.setattr("shutil.copy2", _copy2)
    with pytest.raises(OSError, match="disk full"):
        st.swap_in_candidate()

    for prod in st.SWAP_PRODUCTION_NAMES:
        assert _read(unified / f"{prod}.joblib") == f"old {prod}".encode()
    assert _backups(unified) == []
    assert current_production_changed_at() == before


def test_backup_failure_keeps_changed_at(unified, monkeypatch):
    """写しを作る途中で落ちたら、先に作った写しも書きかけの写しも残らない"""
    _make_models(unified)
    before = current_production_changed_at()
    real_copy2 = shutil.copy2

    def _copy2(src, dst, *a, **k):
        if os.path.basename(str(src)) == "UnifiedStockLightGBM.joblib":
            _write(dst, b"half")  # 書きかけの写し
            raise OSError("no space")
        return real_copy2(src, dst, *a, **k)

    monkeypatch.setattr("shutil.copy2", _copy2)
    with pytest.raises(OSError, match="no space"):
        st.swap_in_candidate()

    for prod in st.SWAP_PRODUCTION_NAMES:
        assert _read(unified / f"{prod}.joblib") == f"old {prod}".encode()
    assert _backups(unified) == []
    assert current_production_changed_at() == before


def test_unrestored_backup_is_kept_and_counted(unified, monkeypatch):
    """戻しに失敗した dst の写しは残り、変わり目に数える。戻せた分の写しは残らない"""
    _make_models(unified)
    before = current_production_changed_at()
    real_copy2 = shutil.copy2
    calls = {"n": 0}

    def _copy2(src, dst, *a, **k):
        name = os.path.basename(str(src))
        if "_candidate" in name:
            calls["n"] += 1
            if calls["n"] == 2:
                raise OSError("disk full")
        # 写しから XGBoost の本番へ戻すコピーだけ落とす
        if name.startswith("UnifiedStockXGBoost_") and "_candidate" not in name:
            raise OSError("restore failed")
        return real_copy2(src, dst, *a, **k)

    monkeypatch.setattr("shutil.copy2", _copy2)
    with pytest.raises(OSError, match="disk full"):
        st.swap_in_candidate()

    left = _backups(unified)
    assert len(left) == 1
    assert left[0].startswith("UnifiedStockXGBoost_")
    assert _read(unified / left[0]) == b"old UnifiedStockXGBoost"
    after = current_production_changed_at()
    assert after != before
    assert after == _backup_changed_at(left[0], _UNIFIED_PRODUCTION_NAMES)
