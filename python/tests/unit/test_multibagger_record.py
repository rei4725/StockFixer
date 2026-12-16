"""#3414: 月次 multibagger の1回の結果を results/multibagger に残すテスト"""

from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

import pytest

from src.domain.types import PositionEvent
from src.orchestration import multibagger_job
from src.orchestration.job_errors import NonRetryableJobError
from src.orchestration.jobs import multibagger_record
from src.screening import positions as positions_mod
from src.screening.positions import add_position
from src.screening.types import MultibaggerCandidate

_TODAY = date(2026, 11, 4)

# entry_date ごとに保有の判定を分ける（AAPL は HOLD、MSFT は EXIT、TSLA は判定できず）
_EVENTS = {
    "2024-01-01": [
        PositionEvent("2024-01-01", "entry", 100.0, 1.0, "entry", 1.0),
        PositionEvent("2024-02-01", "exit", 150.0, 0.0, "end_of_data", 1.5),
    ],
    "2024-01-02": [
        PositionEvent("2024-01-02", "entry", 200.0, 1.0, "entry", 1.0),
        PositionEvent("2024-02-01", "exit", 160.0, 0.0, "ma_break", 0.8),
    ],
    "2024-01-03": [],
}


@pytest.fixture(autouse=True)
def fixed_today(monkeypatch):
    monkeypatch.setattr(multibagger_job, "_today", lambda: _TODAY)


@pytest.fixture
def tmp_positions(tmp_path, monkeypatch):
    path = tmp_path / "multibagger_positions.json"
    monkeypatch.setattr(positions_mod, "get_multibagger_positions_path", lambda: str(path))
    return path


def _candidate(symbol: str, score: float) -> MultibaggerCandidate:
    return MultibaggerCandidate(
        market="us",
        symbol=symbol,
        multibagger_score=score,
        trend_score=0.8,
        growth_score=0.7,
        quality_score=0.6,
        close=120.0,
        revenue_cagr_3y=0.30,
        roe=float("nan") if symbol == "AMD" else 0.25,
        op_margin=0.20,
        net_margin=0.15,
        debt_to_equity=0.4,
        market_cap=5e9,
        fundamentals_missing=False,
    )


def _bars():
    import pandas as pd

    index = pd.bdate_range(end=pd.Timestamp(_TODAY), periods=2, name="Date")
    close = pd.Series([100.0, 150.0], index=index, dtype=float)
    return pd.DataFrame(
        {"Open": close, "High": close, "Low": close, "Close": close, "Volume": 1000},
        index=index,
    )


def _setup_world(monkeypatch, symbols: list[str]) -> list[str]:
    """候補2件（AMD は前の行で判定）と、symbols の保有を置き、知らせの本文を集める。"""
    entries = {"AAPL": "2024-01-01", "MSFT": "2024-01-02", "TSLA": "2024-01-03"}
    for symbol in symbols:
        add_position("us", symbol, entries[symbol], 100.0 if symbol != "MSFT" else 200.0)
    candidates = [_candidate("NVDA", 0.9), _candidate("AMD", 0.7)]
    monkeypatch.setattr(multibagger_job, "screen_trend_candidates", lambda **_: [])
    monkeypatch.setattr(
        multibagger_job,
        "_refresh_fundamentals",
        lambda _trend: multibagger_job._FundamentalsRefresh(
            total=3,
            failed=2,
            missing=1,
            stale_symbols=frozenset({"OLD"}),
            prior_symbols=frozenset({"AMD"}),
        ),
    )
    monkeypatch.setattr(multibagger_job, "apply_quality_gate", lambda _trend: candidates)
    monkeypatch.setattr(multibagger_job, "load_raw_ohlcv", lambda *_: _bars())
    monkeypatch.setattr(
        multibagger_job, "simulate_position", lambda _prices, entry, **_k: _EVENTS[entry]
    )
    calls: list[str] = []
    import src.reporting.discord.discord_utils as discord_utils

    monkeypatch.setattr(
        discord_utils, "send_webhook_text_chunked", lambda msg, **_k: calls.append(msg) or True
    )
    return calls


def _record_dir() -> Path:
    return Path(multibagger_record.get_multibagger_record_dir())


def _only_record() -> dict:
    files = sorted(_record_dir().glob("*.json")) if _record_dir().exists() else []
    assert len(files) == 1, f"記録の JSON が1件でない: {files}"
    return json.loads(files[0].read_text(encoding="utf-8"))


def test_record_has_candidates_actions_and_skipped(tmp_positions, monkeypatch):
    _setup_world(monkeypatch, ["AAPL", "MSFT", "TSLA"])

    payload = multibagger_job.run_monthly_multibagger_screen(market="us")
    record = _only_record()

    assert record["market"] == "us"
    assert record["candidates"] == [
        {
            "symbol": "NVDA",
            "score": 0.9,
            "close": 120.0,
            "revenue_cagr_3y": 0.30,
            "roe": 0.25,
            "prior_row": False,
        },
        {
            "symbol": "AMD",
            "score": 0.7,
            "close": 120.0,
            "revenue_cagr_3y": 0.30,
            "roe": None,
            "prior_row": True,
        },
    ]
    assert record["position_actions"] == [
        {
            "symbol": "AAPL",
            "action": "HOLD",
            "reason": "hold",
            "held_fraction": 1.0,
            "multiple": 1.5,
            "price": 150.0,
            "entry_price": 100.0,
        },
        {
            "symbol": "MSFT",
            "action": "EXIT",
            "reason": "ma_break",
            "held_fraction": 0.0,
            "multiple": 0.8,
            "price": 160.0,
            "entry_price": 200.0,
        },
    ]
    assert record["skipped_positions"] == [{"symbol": "TSLA", "reason": "no_events"}]
    assert record["screen_failed"] is False
    assert record["fundamentals"] == {"failed": 2, "missing": 1, "stale": 1}
    assert record["close_failed"] == []
    assert record["notified"] is True
    assert "message" not in record
    assert record["date"] and record["run_at_jst"]
    # 返す値は今までどおり message を含む
    assert "message" in payload


def test_record_failure_keeps_result_and_job_outcome(tmp_positions, monkeypatch):
    # HOLD と判定できない保有だけの回は台帳の状態を変えないので、2回流して比べられる
    _setup_world(monkeypatch, ["AAPL", "TSLA"])
    normal = multibagger_job.run_monthly_multibagger_screen(market="us")
    with pytest.raises(NonRetryableJobError) as normal_err:
        multibagger_job.raise_if_multibagger_failed(normal)

    def _boom(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(multibagger_record, "write_json_atomic", _boom)
    before = len(os.listdir(_record_dir())) if _record_dir().exists() else 0

    broken = multibagger_job.run_monthly_multibagger_screen(market="us")

    assert broken == normal
    with pytest.raises(NonRetryableJobError) as broken_err:
        multibagger_job.raise_if_multibagger_failed(broken)
    assert str(broken_err.value) == str(normal_err.value)
    after = len(os.listdir(_record_dir())) if _record_dir().exists() else 0
    assert after == before


def test_record_failure_does_not_fail_a_clean_run(tmp_positions, monkeypatch):
    _setup_world(monkeypatch, ["AAPL"])
    monkeypatch.setattr(
        multibagger_job,
        "_refresh_fundamentals",
        lambda _trend: multibagger_job._FundamentalsRefresh(total=2),
    )

    def _boom(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(multibagger_record, "write_json_atomic", _boom)

    payload = multibagger_job.run_monthly_multibagger_screen(market="us")

    assert [a["action"] for a in payload["position_actions"]] == ["HOLD"]
    multibagger_job.raise_if_multibagger_failed(payload)
