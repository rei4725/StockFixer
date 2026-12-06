"""分割の読み手が SplitFetchError を投げても往復の成績が止まらないことのテスト（#2714）"""

from datetime import datetime

import pandas as pd
import run_paper_roundtrips

from src.reporting.paper_roundtrips import build_roundtrips
from src.trading.paper_equity_loaders import SplitFetchError, recording_split_loader


def _orders() -> pd.DataFrame:
    rows = [
        # F は分割の記録が取れない銘柄。生の株数 10 株で組む
        ("b1", "jp", "F", 1, 10, 100.0, datetime(2026, 9, 1, 23, 50), datetime(2026, 9, 2)),
        ("s1", "jp", "F", 2, 10, 110.0, datetime(2026, 9, 3, 7, 30), datetime(2026, 9, 4)),
        # G は分割の記録が取れる銘柄（分割なし）
        ("b2", "jp", "G", 1, 5, 200.0, datetime(2026, 9, 1, 7, 30), datetime(2026, 9, 2)),
        ("s2", "jp", "G", 2, 5, 190.0, datetime(2026, 9, 5, 7, 30), datetime(2026, 9, 6)),
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "order_id",
            "market",
            "symbol",
            "side",
            "qty",
            "fill_price",
            "created_at",
            "filled_at",
        ],
    )


def _failing_loader(market: str, symbol: str):
    if symbol == "F":
        raise SplitFetchError(f"分割の記録の取得失敗: {market}/{symbol}")
    return None


def test_build_roundtrips_counts_raw_qty_when_split_fetch_fails():
    failed: list[str] = []
    trips, open_lots, unmatched = build_roundtrips(
        _orders(), split_loader=recording_split_loader(_failing_loader, failed)
    )
    got = sorted((t.symbol, t.qty, round(t.pnl, 2)) for t in trips)
    assert got == [("F", 10, 100.0), ("G", 5, -50.0)]
    assert open_lots == []
    assert unmatched == {}
    assert failed == ["F"]


def test_main_does_not_stop_and_prints_unadjusted_symbols(monkeypatch, capsys):
    class _Con:
        def close(self):
            pass

    monkeypatch.setattr(run_paper_roundtrips, "get_readonly_connection", lambda: _Con())
    monkeypatch.setattr(run_paper_roundtrips, "load_paper_roundtrip_orders", lambda con: _orders())
    monkeypatch.setattr(run_paper_roundtrips, "_default_split_loader", _failing_loader)
    run_paper_roundtrips.main()
    out = capsys.readouterr().out
    assert "往復の損益の合計: 50" in out
    assert "分割の記録が取れず直さなかった銘柄: 1 件 ['F']" in out
