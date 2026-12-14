"""日次の取得の数を results/data_fetch に残すテスト（#2478）"""

import json
import os
from dataclasses import asdict
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

from src.domain.types import (
    BatchFailure,
    BatchResult,
    MacroMissingSkip,
    MacroStaleSkip,
    StaleBarLag,
)
from src.orchestration.jobs.fetch_record import (
    build_fetch_record,
    get_fetch_record_dir,
    record_fetch,
    write_fetch_record,
)

_GATES = "src.orchestration.jobs.unavailable_gates"
_STEP = SimpleNamespace(issues=[SimpleNamespace(check="price_step")])


def _ok(market: str, symbol: str) -> dict:
    return {"market": market, "symbol": symbol, "status": "success"}


def _skip(market: str, symbol: str, quality=None) -> dict:
    return {"market": market, "symbol": symbol, "status": "skip", "quality_result": quality}


def _batch() -> BatchResult:
    return BatchResult(
        succeeded=[_ok("jp", "7203"), _ok("jp", "6758"), _ok("us", "AAPL")],
        failed=[
            BatchFailure(market="us", symbol="MSFT", error="タイムアウト"),
            BatchFailure(market="jp", symbol="9984", error="取得元の不調"),
        ],
        skipped=[
            _skip("jp", "8306", _STEP),
            _skip("us", "NVDA"),
            _skip("us", "TSLA"),
            _skip("jp", "4063"),
        ],
        macro_stale=[MacroStaleSkip(market="us", symbol="NVDA", columns={"vix": "2026-12-01"})],
        macro_missing=[MacroMissingSkip(market="jp", symbol="4063", columns=["usdjpy"])],
        stale_bar_lags=[StaleBarLag(market="jp", symbol="6758", last_bar="2026-12-01", days=1)],
    )


def _read(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def test_counts_and_lists_by_market(tmp_path):
    """市場ごとの数とエラー・段差・足の欠けの一覧が結果と合うこと"""
    record = build_fetch_record(9, _batch(), {"jp": 5, "us": 4})
    path = write_fetch_record(record, out_dir=str(tmp_path), now=datetime(2026, 12, 3, 6, 0))

    assert path == os.path.join(str(tmp_path), "2026-12-03.json")
    data = _read(path)
    assert data["date"] == "2026-12-03"
    assert data["total"] == 9
    markets = {m["market"]: m for m in data["markets"]}
    assert markets["jp"] == {
        "market": "jp",
        "total": 5,
        "succeeded": 2,
        "skipped": 2,
        "skipped_price_step": 1,
        "skipped_macro": 1,
        "skipped_other": 0,
        "failed": 1,
        "stale_bar_lags": 1,
    }
    assert markets["us"] == {
        "market": "us",
        "total": 4,
        "succeeded": 1,
        "skipped": 2,
        "skipped_price_step": 0,
        "skipped_macro": 1,
        "skipped_other": 1,
        "failed": 1,
        "stale_bar_lags": 0,
    }
    assert data["failed_symbols"] == [
        {"market": "jp", "symbol": "9984", "error": "取得元の不調"},
        {"market": "us", "symbol": "MSFT", "error": "タイムアウト"},
    ]
    assert data["price_step_symbols"] == [{"market": "jp", "symbol": "8306"}]
    assert data["stale_bar_symbols"] == [
        {"market": "jp", "symbol": "6758", "last_bar": "2026-12-01", "days": 1}
    ]


def test_skipped_macro_and_other_symbols_are_named(tmp_path):
    """相場の指標とそのほかで外した銘柄が、市場と銘柄の順の一覧で残ること（#2549）"""
    record = build_fetch_record(9, _batch(), {"jp": 5, "us": 4})
    path = write_fetch_record(record, out_dir=str(tmp_path), now=datetime(2026, 12, 3, 6, 0))

    data = _read(path)
    assert data["skipped_macro_symbols"] == [
        {"market": "jp", "symbol": "4063"},
        {"market": "us", "symbol": "NVDA"},
    ]
    assert data["skipped_other_symbols"] == [
        {"market": "us", "symbol": "TSLA", "raw_rows": 0, "last_raw_date": None, "checks": []}
    ]


def _other_skip_record(raw_data=None, quality=None) -> dict:
    batch = BatchResult(
        skipped=[
            {
                "market": "us",
                "symbol": "KVUE",
                "status": "skip",
                "raw_data": raw_data,
                "quality_result": quality,
            }
        ]
    )
    record = build_fetch_record(1, batch, {"us": 1})
    return asdict(record)


def test_other_skip_without_bars_records_zero_rows():
    """足が1行も取れなかった飛ばしは、行の数 0・最後の日 None・検査の名前は空で残ること（#3254）"""
    data = _other_skip_record(raw_data=None)

    assert data["skipped_other_symbols"] == [
        {"market": "us", "symbol": "KVUE", "raw_rows": 0, "last_raw_date": None, "checks": []}
    ]
    assert data["markets"][0]["skipped_other"] == 1


def test_other_skip_with_few_bars_records_rows_and_last_date():
    """足が数行取れた飛ばしは、行の数と最後の行の日が残ること（#3254）"""
    raw = pd.DataFrame(
        {"Close": [10.0, 11.0, 12.0]},
        index=pd.to_datetime(["2026-12-09", "2026-12-10", "2026-12-11"]),
    )
    data = _other_skip_record(raw_data=raw)

    assert data["skipped_other_symbols"] == [
        {
            "market": "us",
            "symbol": "KVUE",
            "raw_rows": 3,
            "last_raw_date": "2026-12-11",
            "checks": [],
        }
    ]


def test_other_skip_records_quality_check_names():
    """品質の検査の名前を持つ飛ばしは、その名前の list が残ること（#3254）"""
    quality = SimpleNamespace(
        issues=[SimpleNamespace(check="ohlc_consistency"), SimpleNamespace(check="volume_zero")]
    )
    data = _other_skip_record(raw_data=pd.DataFrame(), quality=quality)

    assert data["skipped_other_symbols"] == [
        {
            "market": "us",
            "symbol": "KVUE",
            "raw_rows": 0,
            "last_raw_date": None,
            "checks": ["ohlc_consistency", "volume_zero"],
        }
    ]
    assert data["price_step_symbols"] == []


def test_market_total_from_results_without_market_totals():
    """市場ごとの対象が渡らない回は、結果の数から対象を組むこと"""
    record = build_fetch_record(9, _batch())

    totals = {m.market: m.total for m in record.markets}
    assert totals == {"jp": 5, "us": 4}


def test_same_day_rerun_overwrites(tmp_path):
    """同じ日の2回目は同じファイルを上書きすること"""
    now = datetime(2026, 12, 3, 6, 0)
    write_fetch_record(build_fetch_record(9, _batch()), out_dir=str(tmp_path), now=now)
    path = write_fetch_record(
        build_fetch_record(1, BatchResult(succeeded=[_ok("jp", "7203")])),
        out_dir=str(tmp_path),
        now=now,
    )

    assert os.listdir(str(tmp_path)) == ["2026-12-03.json"]
    data = _read(path)
    assert data["total"] == 1
    assert data["failed_symbols"] == []


def test_write_failure_does_not_raise(tmp_path):
    """書き込みが落ちても例外を出さず、None を返して logger.error に残すこと"""
    with (
        patch(
            "src.orchestration.jobs.fetch_record.write_json_atomic",
            side_effect=OSError("disk full"),
        ),
        patch("src.orchestration.jobs.fetch_record.logger") as logger,
    ):
        path = write_fetch_record(build_fetch_record(9, _batch()), out_dir=str(tmp_path))

    assert path is None
    logger.error.assert_called_once()


def test_build_failure_does_not_raise():
    """記録を組めない結果でも例外を出さないこと"""
    with patch("src.orchestration.jobs.fetch_record.logger") as logger:
        assert record_fetch(1, object()) is None  # type: ignore[arg-type]

    logger.error.assert_called_once()


def test_record_written_even_when_gate_raises():
    """線を超えて RuntimeError になる回でも、その日の記録が書かれていること"""
    from src.orchestration.jobs.unavailable_gates import _raise_if_fetch_mostly_unavailable

    batch = BatchResult(
        succeeded=[],
        failed=[BatchFailure(market="jp", symbol=f"S{i}", error="不調") for i in range(10)],
    )
    with patch(f"{_GATES}._notify_stage_failure"), pytest.raises(RuntimeError):
        _raise_if_fetch_mostly_unavailable(10, batch, {"jp": 10})

    files = os.listdir(get_fetch_record_dir())
    assert len(files) == 1
    data = _read(os.path.join(get_fetch_record_dir(), files[0]))
    assert data["markets"][0]["market"] == "jp"
    assert data["markets"][0]["failed"] == 10
    assert len(data["failed_symbols"]) == 10
