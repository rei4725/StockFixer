"""#3448: build_multibagger_record と write_multibagger_record を直に呼ぶテスト"""

from __future__ import annotations

import json
from datetime import datetime, timezone

from src.orchestration.jobs import multibagger_record
from src.screening.types import MultibaggerCandidate


def _candidate(symbol: str, score, close) -> MultibaggerCandidate:
    return MultibaggerCandidate(
        market="us",
        symbol=symbol,
        multibagger_score=score,
        trend_score=0.8,
        growth_score=0.7,
        quality_score=0.6,
        close=close,
        revenue_cagr_3y=0.30,
        roe=0.25,
        op_margin=0.20,
        net_margin=0.15,
        debt_to_equity=0.4,
        market_cap=5e9,
        fundamentals_missing=False,
    )


def _result(candidates=(), actions=()) -> dict:
    return {
        "market": "us",
        "new_candidates": list(candidates),
        "position_actions": list(actions),
        "skipped_positions": [],
        "screen_failed": False,
        "fundamentals_failed": 0,
        "fundamentals_missing": 0,
        "fundamentals_stale": 0,
        "close_failed": [],
        "notified": True,
    }


def _no_default_dir():
    raise AssertionError("out_dir を渡したのに既定の置き場を引いた")


def test_utc_now_is_cut_by_jst_day_and_written_to_out_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(multibagger_record, "get_multibagger_record_dir", _no_default_dir)
    out_dir = tmp_path / "records"
    now = datetime(2026, 11, 3, 15, 30, 0, tzinfo=timezone.utc)

    path = multibagger_record.write_multibagger_record(_result(), out_dir=str(out_dir), now=now)

    assert path is not None
    files = sorted(p.name for p in out_dir.glob("*.json"))
    assert files == ["2026-11-04_003000_000000.json"]
    record = json.loads((out_dir / files[0]).read_text(encoding="utf-8"))
    assert record["date"] == "2026-11-04"
    assert record["run_at_jst"] == "2026-11-04T00:30:00+09:00"


def test_two_writes_on_the_same_day_keep_both_files(tmp_path):
    first = datetime(2026, 11, 4, 0, 30, 0, tzinfo=timezone.utc)
    second = datetime(2026, 11, 4, 6, 0, 0, 123456, tzinfo=timezone.utc)

    path1 = multibagger_record.write_multibagger_record(_result(), out_dir=str(tmp_path), now=first)
    path2 = multibagger_record.write_multibagger_record(
        _result(), out_dir=str(tmp_path), now=second
    )

    assert path1 is not None and path2 is not None and path1 != path2
    assert sorted(p.name for p in tmp_path.glob("*.json")) == [
        "2026-11-04_093000_000000.json",
        "2026-11-04_150000_123456.json",
    ]


def test_inf_and_none_become_null_and_missing_action_keys_become_null():
    stamp = datetime(2026, 11, 4, 0, 30, tzinfo=timezone.utc)
    candidates = [
        _candidate("NVDA", float("inf"), None),
        _candidate("AMD", None, float("-inf")),
    ]
    actions = [
        {
            "symbol": "AAPL",
            "action": "HOLD",
            "reason": "hold",
            "held_fraction": 1.0,
            "multiple": float("inf"),
            "price": None,
            "entry_price": 100.0,
        },
        {"symbol": "MSFT"},
    ]

    record = multibagger_record.build_multibagger_record(
        _result(candidates, actions), ["AMD"], stamp
    )

    assert [
        (c["symbol"], c["score"], c["close"], c["prior_row"]) for c in record["candidates"]
    ] == [
        ("NVDA", None, None, False),
        ("AMD", None, None, True),
    ]
    assert record["position_actions"] == [
        {
            "symbol": "AAPL",
            "action": "HOLD",
            "reason": "hold",
            "held_fraction": 1.0,
            "multiple": None,
            "price": None,
            "entry_price": 100.0,
        },
        {
            "symbol": "MSFT",
            "action": None,
            "reason": None,
            "held_fraction": None,
            "multiple": None,
            "price": None,
            "entry_price": None,
        },
    ]
    assert record["date"] == "2026-11-04"
    json.dumps(record, allow_nan=False)
