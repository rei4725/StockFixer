"""8:50 の発注の道の ExitModel の読み込みと ML の決済の判定のテスト（#2364）。

models の置き場は tmp_path に差し替え、本物の models を読まない・書かない。
"""

from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.domain.trading_rules import ML_EXIT_PROB_THRESHOLD
from src.trading.execution import selection


@pytest.fixture
def models_dir(monkeypatch, tmp_path):
    """models の置き場を tmp_path に差し替える。"""
    monkeypatch.setattr("src.utils.data_path_utils.get_models_dir", lambda: str(tmp_path))
    return tmp_path


@pytest.fixture
def fake_logger(monkeypatch):
    """selection のロガーを差し替え、ERROR の呼び出しを見る。"""
    mock_logger = MagicMock()
    monkeypatch.setattr(selection, "logger", mock_logger)
    return mock_logger


class _LoadableStub:
    """読み込みが通る ExitModel の stub。"""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.loaded_path: str | None = None

    def load_model(self, path: str) -> None:
        self.loaded_path = path


class _BrokenStub(_LoadableStub):
    """読み込みで例外を出す ExitModel の stub。"""

    def load_model(self, path: str) -> None:
        raise ValueError("broken model")


class _PredictStub:
    """prepare_features と predict を持つ ExitModel の stub。"""

    def __init__(self, proba: list[float]) -> None:
        self._proba = proba

    @staticmethod
    def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
        return df[["symbol"]]

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """本物の ExitModel.predict と同じく、X の index を持つ Series を返す。"""
        return pd.Series(self._proba, index=X.index, name="exit_prob")


class _RaisingPredictStub(_PredictStub):
    """predict で例外を出す stub。"""

    def predict(self, X: pd.DataFrame) -> pd.Series:
        raise RuntimeError("predict failed")


class TestLoadExitModel:
    def test_returns_none_when_file_missing(self, models_dir, monkeypatch, fake_logger):
        monkeypatch.setattr(selection, "ExitModel", _LoadableStub)
        assert selection._load_exit_model("jp") is None
        fake_logger.error.assert_not_called()

    def test_returns_none_and_logs_error_when_load_fails(
        self, models_dir, monkeypatch, fake_logger
    ):
        (models_dir / "jp_ExitModel.joblib").write_bytes(b"x")
        monkeypatch.setattr(selection, "ExitModel", _BrokenStub)
        assert selection._load_exit_model("jp") is None
        fake_logger.error.assert_called_once()

    def test_returns_model_when_loadable(self, models_dir, monkeypatch, fake_logger):
        path = models_dir / "jp_ExitModel.joblib"
        path.write_bytes(b"x")
        monkeypatch.setattr(selection, "ExitModel", _LoadableStub)
        model = selection._load_exit_model("jp")
        assert isinstance(model, _LoadableStub)
        assert model.model_name == "ExitModel"
        assert model.loaded_path == str(path)
        fake_logger.error.assert_not_called()

    def test_reads_file_of_the_given_market_only(self, models_dir, monkeypatch, fake_logger):
        (models_dir / "us_ExitModel.joblib").write_bytes(b"x")
        monkeypatch.setattr(selection, "ExitModel", _LoadableStub)
        assert selection._load_exit_model("jp") is None


class TestComputeMlExitSignals:
    def test_empty_frame_returns_empty_set(self, monkeypatch, fake_logger):
        monkeypatch.setattr(selection, "ExitModel", _PredictStub)
        empty = pd.DataFrame(columns=["symbol"])
        assert selection._compute_ml_exit_signals(empty, _PredictStub([])) == set()

    def test_threshold_is_inclusive(self, monkeypatch, fake_logger):
        """閾値ちょうどは入り、閾値未満は入らない（>=）。"""
        monkeypatch.setattr(selection, "ExitModel", _PredictStub)
        held = pd.DataFrame({"symbol": ["7203", "6758", "9984"]})
        model = _PredictStub(
            [ML_EXIT_PROB_THRESHOLD, ML_EXIT_PROB_THRESHOLD - 0.01, ML_EXIT_PROB_THRESHOLD + 0.01]
        )
        result = selection._compute_ml_exit_signals(held, model)
        assert result == {"7203", "9984"}
        fake_logger.error.assert_not_called()

    def test_default_threshold_is_domain_constant(self, monkeypatch, fake_logger):
        monkeypatch.setattr(selection, "ExitModel", _PredictStub)
        held = pd.DataFrame({"symbol": ["7203"]})
        model = _PredictStub([ML_EXIT_PROB_THRESHOLD])
        assert selection._compute_ml_exit_signals(held, model) == {"7203"}
        assert selection._compute_ml_exit_signals(held, model, threshold=1.01) == set()

    def test_predict_error_returns_empty_set_and_logs_error(self, monkeypatch, fake_logger):
        monkeypatch.setattr(selection, "ExitModel", _RaisingPredictStub)
        held = pd.DataFrame({"symbol": ["7203"]})
        result = selection._compute_ml_exit_signals(held, _RaisingPredictStub([]))
        assert result == set()
        fake_logger.error.assert_called_once()
