"""Claude 講評の要約の要注意の銘柄を、日次のドリフト検査と同じ物差しで選ぶテスト（#3593）。"""

from datetime import datetime, timezone
from unittest.mock import patch

import pandas as pd

from src.reporting import llm_review
from src.reporting.drift_thresholds import DriftThresholds, select_drifted_symbols

_LOAD = "src.reporting.drift_thresholds.load_drift_thresholds"
_BOUNDARY = datetime(2026, 12, 7, 16, 0, 3, tzinfo=timezone.utc)


def _df(accs, ns, maes=None) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "market": ["jp"] * len(accs),
            "symbol": [f"S{i}" for i in range(len(accs))],
            "direction_accuracy": accs,
            "mean_abs_error": maes if maes is not None else [0.01] * len(accs),
            "n_samples": ns,
        }
    )


def _digest(df, changed_at=_BOUNDARY) -> str:
    with patch(_LOAD, return_value=DriftThresholds()):
        return llm_review._build_metrics_digest(df, None, 1, changed_at=changed_at)


def _listed(digest: str) -> list[str]:
    return [row.split(":")[0][2:] for row in digest.splitlines() if row.startswith("- jp/")]


def test_below_min_samples_not_listed_even_if_low_accuracy():
    """min_samples 未満の銘柄は、正解率が低くても要注意に入らない"""
    df = _df([0.10, 0.50, 0.55, 0.60, 0.52, 0.48], [3, 20, 20, 20, 20, 20])
    digest = _digest(df)
    assert "jp/S0" not in _listed(digest)
    assert "jp/S0" not in digest


def test_all_below_min_samples_writes_not_evaluated_line():
    """全銘柄が min_samples に届かない表では、並びが無く判定0銘柄の1行が出る"""
    df = _df([1 / 6] * 10 + [0.5] * 5, [6] * 15)
    digest = _digest(df)
    assert _listed(digest) == []
    assert "要注意・低い順" not in digest
    assert (
        "要注意の判定: 0銘柄（版の境 2026-12-07T16:00:03+00:00 の後の採点が"
        "最小サンプル数 10 に届かない 15 銘柄）"
    ) in digest.splitlines()
    # 全体平均の行は今のまま
    assert "全体平均方向正解率: 27.8%（15銘柄）" in digest


def test_not_evaluated_line_without_boundary():
    """版の境が分からないときは境を書かない"""
    digest = _digest(_df([0.2, 0.4], [3, 5]), changed_at=None)
    assert "要注意の判定: 0銘柄（採点が最小サンプル数 10 に届かない 2 銘柄）" in digest


def test_listed_symbols_match_select_drifted_symbols():
    """判定した銘柄がある表では、select_drifted_symbols の triggered と同じ銘柄が並ぶ"""
    df = _df(
        [0.10, 0.30, 0.35, 0.40, 0.42, 0.20, 0.55],
        [20, 20, 20, 20, 20, 3, 20],
        maes=[0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.09],
    )
    expected = select_drifted_symbols(df, DriftThresholds()).triggered
    expected_names = sorted(f"jp/{s}" for s in expected["symbol"])
    assert expected_names == ["jp/S0", "jp/S6"]
    digest = _digest(df)
    assert sorted(_listed(digest)) == expected_names
    # 正解率の低い順に並ぶ
    assert _listed(digest) == ["jp/S0", "jp/S6"]
    assert "要注意の判定" not in digest


def test_evaluated_without_triggered_writes_none_line():
    """判定した銘柄はあるが線を超えた銘柄が無いときは、並びの代わりに無いと書く"""
    df = _df([0.42, 0.61], [30, 30])
    digest = _digest(df)
    assert _listed(digest) == []
    assert "要注意の銘柄: なし（判定した 2 銘柄のうち線を超えた銘柄なし）" in digest


def test_weekly_review_record_digest_matches_build(tmp_path):
    """記録の digest は Claude に渡す要約と同じ文になる"""
    import json

    from src.reporting.weekly_review_record import write_weekly_review_record

    df = _df([1 / 6] * 3, [6] * 3)
    with (
        patch(_LOAD, return_value=DriftThresholds()),
        patch("src.utils.data_path_utils.get_results_dir", return_value=str(tmp_path)),
    ):
        write_weekly_review_record("2026-12-07", df, None, 1, None, changed_at=_BOUNDARY)
    saved = json.loads((tmp_path / "weekly_review" / "2026-12-07.json").read_text("utf-8"))
    assert saved["digest"] == _digest(df)
    assert "要注意の判定: 0銘柄" in saved["digest"]
