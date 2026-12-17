"""
仮の入れ替えの写しまわりの部品（discard_backups・_remove_backup・production_digests・
_backup_path）を直に確かめるテスト（#3533）

モデルと結果の置き場は tmp_path に向ける。本番の models/ と results/ には触らない。
"""

import hashlib
import os

import pytest

from src.prediction.backtest_promotion import state as st


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    models = tmp_path / "models"
    results = tmp_path / "results"
    (models / "unified").mkdir(parents=True)
    results.mkdir()
    monkeypatch.setattr("src.utils.data_path_utils.get_models_dir", lambda: str(models))
    # 定義元の差し替えは、この間に初めて import した消費先に残るので環境変数で向ける
    monkeypatch.setenv("STOCKFIXER_RESULTS_DIR", str(results))
    return models / "unified", results


def _write(path, data: bytes):
    with open(path, "wb") as f:
        f.write(data)


def _make_models(unified):
    files = {}
    for prod, cand in zip(st.SWAP_PRODUCTION_NAMES, st.CANDIDATE_NAMES):
        _write(unified / f"{prod}.joblib", f"old {prod}".encode())
        _write(unified / f"{cand}.joblib", f"new {prod}".encode())
        files[prod] = (unified / f"{prod}.joblib", unified / f"{cand}.joblib")
    return files


# ---------------------------------------------------------------------------
# discard_backups・_remove_backup
# ---------------------------------------------------------------------------


def test_discard_backups_removes_existing_backups(dirs):
    """在る写しを全部消す"""
    unified, _ = dirs
    backups = []
    for prod in st.SWAP_PRODUCTION_NAMES:
        path = unified / f"{prod}_20261218_030000.joblib"
        _write(path, b"backup")
        backups.append(str(path))

    st.discard_backups(backups)

    assert all(not os.path.exists(b) for b in backups)


def test_discard_backups_skips_missing_backup(dirs):
    """無い写しは飛ばし、例外を出さずに残りを消す"""
    unified, _ = dirs
    missing = unified / "UnifiedStockXGBoost_20261218_030000.joblib"
    present = unified / "UnifiedStockLightGBM_20261218_030000.joblib"
    _write(present, b"backup")

    st.discard_backups([str(missing), str(present)])

    assert not missing.exists()
    assert not present.exists()


def test_discard_backups_continues_after_oserror(dirs, monkeypatch, caplog):
    """1つ目の写しが消せなくても、ERROR を残して2つ目を消し、例外は外に出さない"""
    unified, _ = dirs
    first = unified / "UnifiedStockXGBoost_20261218_030000.joblib"
    second = unified / "UnifiedStockLightGBM_20261218_030000.joblib"
    _write(first, b"backup 1")
    _write(second, b"backup 2")

    real_remove = os.remove
    calls = []

    def flaky_remove(path, *args, **kwargs):
        calls.append(str(path))
        if len(calls) == 1:
            raise PermissionError("locked")
        return real_remove(path, *args, **kwargs)

    monkeypatch.setattr(st.os, "remove", flaky_remove)

    with caplog.at_level("ERROR"):
        st.discard_backups([str(first), str(second)])

    assert calls == [str(first), str(second)]
    assert first.exists()
    assert not second.exists()
    errors = [
        r
        for r in caplog.records
        if r.levelname == "ERROR" and "要らなくなった写しを消せなかった" in r.getMessage()
    ]
    assert len(errors) == 1
    assert str(first) in errors[0].getMessage()


# ---------------------------------------------------------------------------
# production_digests
# ---------------------------------------------------------------------------


def test_production_digests_returns_sha256_per_production(dirs):
    """本番の名前ごとに、中身の sha256 の16進を返す"""
    unified, _ = dirs
    files = _make_models(unified)

    digests = st.production_digests()

    assert set(digests) == set(st.SWAP_PRODUCTION_NAMES)
    for prod, (production, _) in files.items():
        with open(production, "rb") as f:
            expected = hashlib.sha256(f.read()).hexdigest()
        assert digests[prod] == expected
    # 中身が違えば印も違う（取り違えに気づける）
    assert len(set(digests.values())) == len(st.SWAP_PRODUCTION_NAMES)


def test_production_digests_raises_when_production_missing(dirs):
    """本番のファイルが1つ無ければ FileNotFoundError（OSError の仲間）を投げる"""
    unified, _ = dirs
    _make_models(unified)
    os.remove(unified / f"{st.SWAP_PRODUCTION_NAMES[1]}.joblib")

    with pytest.raises(FileNotFoundError):
        st.production_digests()
    assert issubclass(FileNotFoundError, OSError)


# ---------------------------------------------------------------------------
# _backup_path
# ---------------------------------------------------------------------------


def test_backup_path_without_existing_backup(dirs):
    """写しが無ければ `<名前>_<stamp>.joblib` を dst と同じフォルダに返す"""
    unified, _ = dirs
    dst = str(unified / "UnifiedStockXGBoost.joblib")

    path = st._backup_path(dst, "20261218_030000")

    assert path == os.path.join(str(unified), "UnifiedStockXGBoost_20261218_030000.joblib")


def test_backup_path_adds_2_when_backup_exists(dirs):
    """同じ名前の写しが在れば `_2` を足す"""
    unified, _ = dirs
    dst = str(unified / "UnifiedStockXGBoost.joblib")
    _write(unified / "UnifiedStockXGBoost_20261218_030000.joblib", b"b1")

    path = st._backup_path(dst, "20261218_030000")

    assert path == os.path.join(str(unified), "UnifiedStockXGBoost_20261218_030000_2.joblib")


def test_backup_path_adds_3_when_2_also_exists(dirs):
    """`_2` も在れば `_3` を返す"""
    unified, _ = dirs
    dst = str(unified / "UnifiedStockXGBoost.joblib")
    _write(unified / "UnifiedStockXGBoost_20261218_030000.joblib", b"b1")
    _write(unified / "UnifiedStockXGBoost_20261218_030000_2.joblib", b"b2")

    path = st._backup_path(dst, "20261218_030000")

    assert path == os.path.join(str(unified), "UnifiedStockXGBoost_20261218_030000_3.joblib")
    assert os.path.dirname(path) == os.path.dirname(dst)
