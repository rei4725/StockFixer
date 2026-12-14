"""--batch が使わない引数を黙って捨てずに断る（#3295）。

run_data_creation.py と run_model_creation.py の --batch はウォッチリストの全銘柄を回し、
--market・--symbol・期間を見ない。1銘柄・指定の期間のつもりの呼び出しが全銘柄の
DB の書き込みとモデルの学習し直しになるので、parse_args の直後に理由を返す関数で判定し、
当たれば取得も学習も呼ばずに parser.error（終了コード 2）で止める。
"""

import sys
from unittest.mock import patch

import pytest
import run_data_creation
import run_model_creation

from src.domain.types import BatchResult


def _run_data(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["run_data_creation.py", *argv])
    with (
        patch("src.orchestration.port_wiring.wire_ports"),
        patch.object(run_data_creation, "load_target_symbols", return_value=[]) as load,
        patch.object(
            run_data_creation, "run_batch_pipeline", return_value=BatchResult()
        ) as pipeline,
        patch.object(run_data_creation, "run_single", return_value=True) as single,
        patch.object(run_data_creation.yf_client, "set_no_cache") as no_cache,
    ):
        mocks = {"load": load, "pipeline": pipeline, "single": single, "no_cache": no_cache}
        try:
            run_data_creation.main()
        except SystemExit as exc:
            mocks["exit"] = exc
    return mocks


def _run_model(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["run_model_creation.py", *argv])
    with (
        patch("src.orchestration.port_wiring.wire_ports"),
        patch.object(run_model_creation, "load_target_symbols", return_value=[]) as load,
        patch.object(run_model_creation, "run_batch_training") as training,
        patch.object(run_model_creation, "run_single") as single,
    ):
        mocks = {"load": load, "training": training, "single": single}
        try:
            run_model_creation.main()
        except SystemExit as exc:
            mocks["exit"] = exc
    return mocks


@pytest.mark.parametrize(
    "argv",
    [
        ["--batch", "--symbol", "7203"],
        ["--batch", "--market", "jp"],
        ["--batch", "--start_date", "2024-01-01"],
        ["--batch", "--end_date", "2024-12-31"],
        ["--batch", "--market", "jp", "--symbol", "7203", "--start_date", "2024-01-01"],
        ["--batch", "--fetch-only", "--symbol", "7203"],
    ],
)
def test_data_batch_rejects_ignored_args(monkeypatch, capsys, argv):
    mocks = _run_data(monkeypatch, *argv)

    assert "exit" in mocks, "止まらずに流れた"
    assert mocks["exit"].code == 2
    mocks["load"].assert_not_called()
    mocks["pipeline"].assert_not_called()
    mocks["single"].assert_not_called()
    assert "--batch を外して" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv, fetch_only, no_cache",
    [
        (["--batch"], False, False),
        (["--batch", "--fetch-only"], True, False),
        (["--batch", "--no-cache"], False, True),
    ],
)
def test_data_batch_valid_calls_run(monkeypatch, argv, fetch_only, no_cache):
    mocks = _run_data(monkeypatch, *argv)

    assert "exit" not in mocks
    mocks["pipeline"].assert_called_once_with([], fetch_only=fetch_only)
    mocks["single"].assert_not_called()
    assert mocks["no_cache"].called is no_cache


def test_data_single_with_period_runs_single(monkeypatch):
    mocks = _run_data(
        monkeypatch,
        "--market",
        "jp",
        "--symbol",
        "7203",
        "--start_date",
        "2024-01-01",
        "--end_date",
        "2024-12-31",
    )

    assert "exit" not in mocks
    mocks["single"].assert_called_once_with(
        "jp", "7203", "2024-01-01", "2024-12-31", fetch_only=False
    )
    mocks["pipeline"].assert_not_called()


@pytest.mark.parametrize(
    "argv",
    [
        ["--batch", "--market", "jp", "--symbol", "7203"],
        ["--batch", "--market", "jp"],
        ["--batch", "--symbol", "7203"],
        ["--batch", "--horizons", "1", "3", "--symbol", "7203"],
    ],
)
def test_model_batch_rejects_ignored_args(monkeypatch, capsys, argv):
    mocks = _run_model(monkeypatch, *argv)

    assert "exit" in mocks, "止まらずに流れた"
    assert mocks["exit"].code == 2
    mocks["load"].assert_not_called()
    mocks["training"].assert_not_called()
    mocks["single"].assert_not_called()
    assert "--batch を外して" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv, horizons",
    [
        (["--batch"], [1]),
        (["--batch", "--horizons", "1", "3"], [1, 3]),
    ],
)
def test_model_batch_valid_calls_run(monkeypatch, argv, horizons):
    mocks = _run_model(monkeypatch, *argv)

    assert "exit" not in mocks
    assert [c.kwargs["horizon"] for c in mocks["training"].call_args_list] == horizons
    mocks["single"].assert_not_called()


def test_model_single_runs_single(monkeypatch):
    mocks = _run_model(monkeypatch, "--market", "jp", "--symbol", "7203", "--horizons", "1", "3")

    assert "exit" not in mocks
    assert [c.kwargs["horizon"] for c in mocks["single"].call_args_list] == [1, 3]
    mocks["training"].assert_not_called()


@pytest.mark.parametrize(
    "batch, market, symbol, start_date, end_date, rejected",
    [
        (True, None, None, None, None, False),
        (False, "jp", "7203", None, None, False),
        (False, "jp", "7203", "2024-01-01", "2024-12-31", False),
        (False, None, None, None, None, False),
        (True, None, "7203", None, None, True),
        (True, "jp", None, None, None, True),
        (True, None, None, "2024-01-01", None, True),
        (True, None, None, None, "2024-12-31", True),
        (True, "jp", "7203", "2024-01-01", None, True),
    ],
)
def test_data_batch_ignored_args_error(batch, market, symbol, start_date, end_date, rejected):
    message = run_data_creation.batch_ignored_args_error(
        batch=batch,
        market=market,
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
    )
    assert (message is not None) is rejected


@pytest.mark.parametrize(
    "batch, market, symbol, rejected",
    [
        (True, None, None, False),
        (False, "jp", "7203", False),
        (False, None, None, False),
        (True, "jp", "7203", True),
        (True, "jp", None, True),
        (True, None, "7203", True),
    ],
)
def test_model_batch_ignored_args_error(batch, market, symbol, rejected):
    message = run_model_creation.batch_ignored_args_error(batch=batch, market=market, symbol=symbol)
    assert (message is not None) is rejected
