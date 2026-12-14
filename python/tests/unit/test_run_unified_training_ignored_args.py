"""run_unified_model_training.py が使わない引数を黙って捨てずに断る（#3309）。

--no-both を付けないと XGBoost と LightGBM の両方を本番の名前で学習・保存し、
--model-name と --model-type を見ない。--no-both でも --model-name は horizon 1 にしか
当たらず、ほかの horizon は本番の名前で上書きする。名前を付けた試しの学習が本番の
統合モデルを上書きしないよう、parse_args の直後に理由を返す関数で判定し、当たれば
学習を呼ばずに parser.error（終了コード 2）で止める。
"""

import sys
from unittest.mock import patch

import pytest
import run_unified_model_training


def _run(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["run_unified_model_training.py", *argv])
    with (
        patch("src.orchestration.port_wiring.wire_ports"),
        patch.object(run_unified_model_training, "train_unified_models_batch") as batch,
    ):
        mocks = {"batch": batch}
        try:
            run_unified_model_training.main()
        except SystemExit as exc:
            mocks["exit"] = exc
    return mocks


@pytest.mark.parametrize(
    "argv, hint",
    [
        (["--model-name", "UnifiedStockXGBoost_challenger"], "--no-both"),
        (["--model-type", "LightGBMModel"], "--no-both"),
        (["--model-type", "XGBoostModel"], "--no-both"),
        (["--model-name", "X", "--model-type", "LightGBMModel"], "--no-both"),
        (["--model-name", "X", "--horizons", "1", "3"], "--no-both"),
        (["--no-both", "--model-name", "X", "--horizons", "1", "3"], "--horizons"),
        (["--no-both", "--model-name", "X", "--horizons", "3"], "--horizons"),
    ],
)
def test_rejects_ignored_args(monkeypatch, capsys, argv, hint):
    mocks = _run(monkeypatch, *argv)

    assert "exit" in mocks, "止まらずに流れた"
    assert mocks["exit"].code == 2
    mocks["batch"].assert_not_called()
    assert hint in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv, expected",
    [
        ([], dict(horizons=[1], both=True, model_type="XGBoostModel", model_name=None)),
        (
            ["--horizons", "1", "3", "5", "10"],
            dict(horizons=[1, 3, 5, 10], both=True, model_type="XGBoostModel", model_name=None),
        ),
        (
            ["--no-both", "--model-type", "LightGBMModel"],
            dict(horizons=[1], both=False, model_type="LightGBMModel", model_name=None),
        ),
        (
            ["--no-both", "--model-name", "X"],
            dict(horizons=[1], both=False, model_type="XGBoostModel", model_name="X"),
        ),
        (
            ["--no-both", "--model-name", "X", "--horizons", "1"],
            dict(horizons=[1], both=False, model_type="XGBoostModel", model_name="X"),
        ),
        (
            ["--no-both", "--horizons", "1", "3"],
            dict(horizons=[1, 3], both=False, model_type="XGBoostModel", model_name=None),
        ),
    ],
)
def test_valid_calls_run(monkeypatch, argv, expected):
    mocks = _run(monkeypatch, *argv)

    assert "exit" not in mocks
    mocks["batch"].assert_called_once_with(**expected)


@pytest.mark.parametrize(
    "both, model_type, model_name, horizons, rejected",
    [
        (True, None, None, [1], False),
        (True, None, None, [1, 3, 5, 10], False),
        (False, "LightGBMModel", None, [1], False),
        (False, None, "X", [1], False),
        (False, "LightGBMModel", "X", [1], False),
        (False, None, None, [1, 3], False),
        (True, None, "X", [1], True),
        (True, "LightGBMModel", None, [1], True),
        (True, "XGBoostModel", None, [1], True),
        (False, None, "X", [1, 3], True),
        (False, None, "X", [3], True),
    ],
)
def test_unified_ignored_args_error(both, model_type, model_name, horizons, rejected):
    message = run_unified_model_training.unified_ignored_args_error(
        both=both, model_type=model_type, model_name=model_name, horizons=horizons
    )
    assert (message is not None) is rejected
