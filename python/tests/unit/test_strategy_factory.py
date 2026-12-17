"""戦略ファクトリー（#369 Phase 1）のユニットテスト"""

import json
import math
import os
import tempfile
import unittest
from datetime import datetime
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
from tests.unit.backtest.factory_gate_synthetic import champion_evaluation, daily_return_series

from src.backtest import factory_report
from src.backtest.factory import (
    _MIN_SYMBOL_ROWS,
    _MTF_WARMUP_CALENDAR_DAYS,
    _WARMUP_CALENDAR_DAYS,
    _load_symbol_data,
    _window_bounds,
    apply_gate,
    build_rule,
    control_hypotheses,
    evaluate_hypothesis,
    run_factory_batch,
    sample_hypotheses,
    write_report,
)
from src.backtest.types import FactoryEvaluation, FactoryHypothesis
from src.infrastructure.in_memory import InMemoryTextReviewPort
from src.market_data.technical import add_technical_indicators

_ATOMIC_SPEC = {
    "type": "atomic",
    "rule": "ema_momentum",
    "params": {"fast_window": 8, "slow_window": 21},
}


def _make_ohlcv(n=600, seed=42, trend=0.0005):
    """合成 OHLCV（上昇トレンド + ノイズ）を生成する。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(trend, 0.015, n)))
    return pd.DataFrame(
        {
            "Open": close * (1 + rng.normal(0, 0.003, n)),
            "High": close * (1 + abs(rng.normal(0, 0.006, n))),
            "Low": close * (1 - abs(rng.normal(0, 0.006, n))),
            "Close": close,
            "Volume": rng.integers(1000, 50000, n).astype(float),
        },
        index=dates,
    )


class TestFactoryHypothesis(unittest.TestCase):
    """FactoryHypothesis のハッシュ・ラベルのテスト"""

    def test_hash_is_deterministic(self):
        h1 = FactoryHypothesis(rule_spec=_ATOMIC_SPEC, market="jp")
        h2 = FactoryHypothesis(rule_spec=dict(_ATOMIC_SPEC), market="jp")
        self.assertEqual(h1.hypothesis_hash, h2.hypothesis_hash)
        self.assertEqual(len(h1.hypothesis_hash), 12)

    def test_hash_differs_by_spec_and_market(self):
        h1 = FactoryHypothesis(rule_spec=_ATOMIC_SPEC, market="jp")
        h2 = FactoryHypothesis(rule_spec=_ATOMIC_SPEC, market="us")
        h3 = FactoryHypothesis(
            rule_spec={"type": "atomic", "rule": "rsi_contrarian", "params": {}},
            market="jp",
        )
        self.assertNotEqual(h1.hypothesis_hash, h2.hypothesis_hash)
        self.assertNotEqual(h1.hypothesis_hash, h3.hypothesis_hash)

    def test_is_control_does_not_change_hash(self):
        h1 = FactoryHypothesis(rule_spec=_ATOMIC_SPEC, market="jp", is_control=False)
        h2 = FactoryHypothesis(rule_spec=_ATOMIC_SPEC, market="jp", is_control=True)
        self.assertEqual(h1.hypothesis_hash, h2.hypothesis_hash)

    def test_label_for_composite(self):
        spec = {
            "type": "and",
            "rules": [
                _ATOMIC_SPEC,
                {"type": "atomic", "rule": "volume_breakout", "params": {"volume_ratio": 2.0}},
            ],
        }
        h = FactoryHypothesis(rule_spec=spec, market="jp")
        self.assertIn("and(", h.label)
        self.assertIn("ema_momentum", h.label)
        self.assertIn("volume_breakout", h.label)


class TestBuildRule(unittest.TestCase):
    """build_rule のテスト"""

    def test_atomic_rule_with_params(self):
        rule = build_rule(_ATOMIC_SPEC)
        self.assertEqual(rule.name, "ema_momentum")
        self.assertEqual(rule.fast_window, 8)
        self.assertEqual(rule.slow_window, 21)

    def test_and_composite(self):
        spec = {
            "type": "and",
            "rules": [
                _ATOMIC_SPEC,
                {"type": "atomic", "rule": "rsi_contrarian", "params": {}},
            ],
        }
        rule = build_rule(spec)
        self.assertTrue(rule.name.startswith("and_"))

    def test_unknown_rule_raises(self):
        with self.assertRaises(ValueError):
            build_rule({"type": "atomic", "rule": "nonexistent", "params": {}})

    def test_composite_with_one_child_raises(self):
        with self.assertRaises(ValueError):
            build_rule({"type": "and", "rules": [_ATOMIC_SPEC]})


class TestSampler(unittest.TestCase):
    """sample_hypotheses / control_hypotheses のテスト"""

    def test_respects_budget(self):
        sampled = sample_hypotheses("jp", budget=5, existing_hashes=set(), seed=1)
        self.assertEqual(len(sampled), 5)

    def test_no_duplicates_within_batch_or_existing(self):
        first = sample_hypotheses("jp", budget=8, existing_hashes=set(), seed=1)
        hashes = {h.hypothesis_hash for h in first}
        self.assertEqual(len(hashes), 8)
        second = sample_hypotheses("jp", budget=8, existing_hashes=hashes, seed=1)
        self.assertTrue(hashes.isdisjoint({h.hypothesis_hash for h in second}))

    def test_deterministic_with_seed(self):
        a = sample_hypotheses("jp", budget=5, existing_hashes=set(), seed=7)
        b = sample_hypotheses("jp", budget=5, existing_hashes=set(), seed=7)
        self.assertEqual([h.hypothesis_hash for h in a], [h.hypothesis_hash for h in b])

    def test_controls_are_six_default_atomics(self):
        controls = control_hypotheses("jp")
        self.assertEqual(len(controls), 6)
        self.assertTrue(all(c.is_control for c in controls))
        self.assertTrue(all(c.rule_spec["type"] == "atomic" for c in controls))


class TestApplyGate(unittest.TestCase):
    """apply_gate のテスト（チャンピオン比較は日次リターンの Sharpe 差の検定）"""

    def _make_eval(self, candidate_mean: float = 0.003, **kwargs):
        defaults = dict(
            hypothesis=FactoryHypothesis(rule_spec=_ATOMIC_SPEC, market="jp"),
            sharpe_ratio=2.0,
            num_trades=50,
            max_drawdown=-0.10,
            dsr=0.97,
            pbo=0.30,
            n_effective_symbols=50,
            portfolio_returns=daily_return_series(candidate_mean, seed=0),
        )
        defaults.update(kwargs)
        return FactoryEvaluation(**defaults)

    def test_passes_when_all_conditions_met(self):
        ev = self._make_eval()
        apply_gate(ev, champion_evaluation())
        self.assertTrue(ev.gate_passed)
        self.assertEqual(ev.gate_reasons, [])
        self.assertGreater(ev.champion_z, 1.645)

    def test_fails_on_low_trades(self):
        ev = self._make_eval(num_trades=10)
        apply_gate(ev, champion_evaluation())
        self.assertFalse(ev.gate_passed)
        self.assertTrue(any("num_trades" in r for r in ev.gate_reasons))

    def test_fails_on_low_dsr(self):
        ev = self._make_eval(dsr=0.80)
        apply_gate(ev, champion_evaluation())
        self.assertFalse(ev.gate_passed)

    def test_high_pbo_does_not_block_gate(self):
        # PBO はバッチ診断へ降格。高 PBO でも他条件を満たせばゲートは通る。
        ev = self._make_eval(pbo=0.70)
        apply_gate(ev, champion_evaluation())
        self.assertTrue(ev.gate_passed)
        self.assertFalse(any("pbo" in r for r in ev.gate_reasons))

    def test_fails_on_deep_drawdown(self):
        ev = self._make_eval(max_drawdown=-0.40)
        apply_gate(ev, champion_evaluation())
        self.assertFalse(ev.gate_passed)

    def test_fails_when_not_significantly_beating_champion(self):
        # 候補とチャンピオンが同じ実力なら、Sharpe 差は有意にならず不合格
        ev = self._make_eval(candidate_mean=0.001)
        apply_gate(ev, champion_evaluation(daily_mean=0.001))
        self.assertFalse(ev.gate_passed)
        self.assertTrue(any("z=" in r for r in ev.gate_reasons))

    def test_fails_when_candidate_has_no_daily_returns(self):
        """日次リターンが無い候補は検定できないため不合格に倒す（別の物差しで比べない）。"""
        ev = self._make_eval(portfolio_returns=None)
        apply_gate(ev, champion_evaluation())
        self.assertFalse(ev.gate_passed)
        self.assertTrue(any("検定できない" in r for r in ev.gate_reasons))

    def test_champion_missing_fails_closed(self):
        """チャンピオンが無い（対照群全滅）ときは fail-closed で不合格にする（#627）。

        以前は「チャンピオン条件を丸ごとスキップ」する fail-open だったため、
        最も強いゲートが無言で外れて質の悪い仮説が通過し得た。
        """
        ev = self._make_eval()
        apply_gate(ev, None)
        self.assertFalse(ev.gate_passed)
        self.assertTrue(any("チャンピオン" in r for r in ev.gate_reasons))


class TestLoadSymbolData(unittest.TestCase):
    """_load_symbol_data の助走（ウォームアップ）区間処理のテスト（#629）"""

    def _ohlcv(self, start, periods=400):
        dates = pd.bdate_range(start=start, periods=periods)
        close = 100 + np.arange(len(dates), dtype=float)
        return pd.DataFrame(
            {
                "Open": close,
                "High": close + 1,
                "Low": close - 1,
                "Close": close,
                "Volume": np.full(len(dates), 10000.0),
            },
            index=dates,
        )

    @patch("src.backtest.factory.get_backtest_data_port")
    def test_download_start_is_extended_by_warmup(self, mock_get_port):
        port = MagicMock()
        recorded = {}

        def _download(ticker, start=None, end=None):
            recorded["start"] = start
            recorded["end"] = end
            return self._ohlcv(start="2024-01-01")

        port.download.side_effect = _download
        port.add_technical_indicators.side_effect = lambda df, warmup=None: df
        mock_get_port.return_value = port

        _load_symbol_data("jp", ["AAA"], start="2024-06-01", end="2024-12-01")

        # 週足・月足の暖めのため、取得の始まりは本番と同じ深さまで前へずらす（#3531）
        expected_fetch_start = (
            pd.Timestamp("2024-06-01") - pd.Timedelta(days=_MTF_WARMUP_CALENDAR_DAYS)
        ).strftime("%Y-%m-%d")
        self.assertEqual(recorded["start"], expected_fetch_start)
        self.assertEqual(recorded["end"], "2024-12-01")

    @patch("src.backtest.factory.get_backtest_data_port")
    def test_warmup_rows_are_kept_in_result(self, mock_get_port):
        """助走区間の行は返却データに残す（評価期間への切り出しは evaluate_hypothesis、#3493）。"""
        port = MagicMock()
        port.download.side_effect = lambda ticker, start=None, end=None: self._ohlcv(
            start=start, periods=len(pd.bdate_range(start, end))
        )
        port.add_technical_indicators.side_effect = lambda df, warmup=None: df
        mock_get_port.return_value = port

        data = _load_symbol_data("jp", ["AAA"], start="2024-06-01", end="2024-12-01")

        self.assertIn("AAA", data)
        self.assertLess(data["AAA"].index.min(), pd.Timestamp("2024-06-01"))
        # 表の行は助走の始まりから。それより前の足は週足・月足の暖めにだけ使う（#3531）
        self.assertGreaterEqual(
            data["AAA"].index.min(),
            pd.Timestamp("2024-06-01") - pd.Timedelta(days=_WARMUP_CALENDAR_DAYS),
        )
        self.assertGreaterEqual(
            int((data["AAA"].index >= pd.Timestamp("2024-06-01")).sum()), _MIN_SYMBOL_ROWS
        )

    @patch("src.backtest.factory.get_backtest_data_port")
    def test_thin_eval_window_is_skipped_even_with_enough_raw_rows(self, mock_get_port):
        """助走込みの生データが_MIN_SYMBOL_ROWS以上でも、評価期間側が薄ければ除外する。"""
        port = MagicMock()
        # 助走開始日から _MIN_SYMBOL_ROWS を超える営業日数を返すが、大半が助走区間に
        # 落ちるため、start以降（評価期間側）は _MIN_SYMBOL_ROWS を割り込む設定。
        raw_periods = _MIN_SYMBOL_ROWS + 30
        warmup_start = pd.Timestamp("2024-06-01") - pd.Timedelta(days=_WARMUP_CALENDAR_DAYS)
        port.download.side_effect = lambda ticker, start=None, end=None: self._ohlcv(
            start=warmup_start, periods=raw_periods
        )
        port.add_technical_indicators.side_effect = lambda df, warmup=None: df
        mock_get_port.return_value = port

        data = _load_symbol_data("jp", ["AAA"], start="2024-06-01", end="2024-12-01")

        self.assertNotIn("AAA", data)


class TestEvaluateHypothesis(unittest.TestCase):
    """evaluate_hypothesis のテスト（合成データ・実 Backtester）"""

    def test_returns_window_returns_of_expected_length(self):
        data = {"AAA": _make_ohlcv(seed=1), "BBB": _make_ohlcv(seed=2)}
        windows = _window_bounds("2024-01-01", "2026-04-01", 8)
        h = FactoryHypothesis(rule_spec=_ATOMIC_SPEC, market="jp")

        ev = evaluate_hypothesis(h, data, windows)

        self.assertEqual(len(ev.window_returns), 8)
        self.assertEqual(ev.n_symbols, 2)
        self.assertIsInstance(ev.sharpe_ratio, float)

    def test_zero_signal_rule_yields_empty_metrics(self):
        # rsi_contrarian は rsi 列がないとシグナルゼロ → 取引なし
        data = {"AAA": _make_ohlcv(seed=1)}
        windows = _window_bounds("2024-01-01", "2026-04-01", 4)
        h = FactoryHypothesis(
            rule_spec={"type": "atomic", "rule": "rsi_contrarian", "params": {}},
            market="jp",
        )

        ev = evaluate_hypothesis(h, data, windows)

        self.assertEqual(ev.num_trades, 0)
        self.assertEqual(ev.window_returns, [0.0] * 4)


class TestWriteReport(unittest.TestCase):
    """write_report のテスト"""

    def test_writes_immutable_json_with_contract_fields(self):
        ev = FactoryEvaluation(
            hypothesis=FactoryHypothesis(rule_spec=_ATOMIC_SPEC, market="jp"),
            sharpe_ratio=1.5,
            dsr=0.96,
            pbo=0.2,
            num_trades=40,
            max_drawdown=-0.1,
            window_returns=[0.01] * 8,
            n_symbols=3,
        )
        with tempfile.TemporaryDirectory() as tmp:
            with patch("src.backtest.factory_report.get_results_dir", return_value=tmp):
                path = write_report(ev, champion_sharpe=1.0, period=("2024-01-01", "2026-01-01"))

            self.assertTrue(os.path.exists(path))
            self.assertFalse(os.path.exists(path + ".tmp"))
            with open(path, encoding="utf-8") as f:
                report = json.load(f)

        self.assertEqual(report["schema_version"], 1)
        self.assertEqual(report["hypothesis_hash"], ev.hypothesis.hypothesis_hash)
        self.assertIn(f"[factory:{ev.hypothesis.hypothesis_hash}]", report["issue_title"])
        self.assertIn("strategy-factory", report["labels"])
        self.assertIn("Deflated Sharpe", report["issue_body"])
        self.assertEqual(report["gate"]["dsr"], 0.96)
        # 低 PBO のときは警告注記を出さない
        self.assertNotIn("バッチPBO", report["issue_body"])

    def test_high_batch_pbo_adds_warning_to_body(self):
        ev = FactoryEvaluation(
            hypothesis=FactoryHypothesis(rule_spec=_ATOMIC_SPEC, market="jp"),
            sharpe_ratio=1.5,
            dsr=0.96,
            pbo=0.70,  # 高 PBO
            num_trades=40,
            max_drawdown=-0.1,
            window_returns=[0.01] * 8,
            n_symbols=3,
        )
        with tempfile.TemporaryDirectory() as tmp:
            with patch("src.backtest.factory_report.get_results_dir", return_value=tmp):
                path = write_report(ev, champion_sharpe=1.0, period=("2024-01-01", "2026-01-01"))
            with open(path, encoding="utf-8") as f:
                report = json.load(f)
        self.assertIn("バッチPBO", report["issue_body"])
        self.assertIn("過学習リスク", report["issue_body"])

    def test_review_section_embedded_when_provided(self):
        ev = FactoryEvaluation(
            hypothesis=FactoryHypothesis(rule_spec=_ATOMIC_SPEC, market="jp"),
            sharpe_ratio=1.5,
            dsr=0.96,
            pbo=0.2,
            num_trades=40,
            max_drawdown=-0.1,
            window_returns=[0.01] * 8,
            n_symbols=3,
        )
        review = {
            "risk_level": "high",
            "assessment": "窓1のみに依存した成績。",
            "concerns": ["窓1以外はほぼ横ばい"],
        }
        with tempfile.TemporaryDirectory() as tmp:
            with patch("src.backtest.factory_report.get_results_dir", return_value=tmp):
                path = write_report(
                    ev, champion_sharpe=1.0, period=("2024-01-01", "2026-01-01"), review=review
                )
            with open(path, encoding="utf-8") as f:
                report = json.load(f)
        self.assertIn("Claude批判的レビュー", report["issue_body"])
        self.assertIn("窓1のみに依存した成績。", report["issue_body"])
        self.assertIn("窓1以外はほぼ横ばい", report["issue_body"])
        self.assertIn("risk_level=high", report["issue_body"])
        self.assertEqual(report["review"], review)

    def test_review_section_omitted_when_none(self):
        ev = FactoryEvaluation(
            hypothesis=FactoryHypothesis(rule_spec=_ATOMIC_SPEC, market="jp"),
            sharpe_ratio=1.5,
            dsr=0.96,
            pbo=0.2,
            num_trades=40,
            max_drawdown=-0.1,
            window_returns=[0.01] * 8,
            n_symbols=3,
        )
        with tempfile.TemporaryDirectory() as tmp:
            with patch("src.backtest.factory_report.get_results_dir", return_value=tmp):
                path = write_report(ev, champion_sharpe=1.0, period=("2024-01-01", "2026-01-01"))
            with open(path, encoding="utf-8") as f:
                report = json.load(f)
        self.assertNotIn("Claude批判的レビュー", report["issue_body"])
        self.assertIsNone(report["review"])


class TestRunFactoryBatch(unittest.TestCase):
    """run_factory_batch の結合テスト（ポート・DB をモック）"""

    # #628: この銘柄・データパラメータ・budget/seed の組み合わせは、実際に合格仮説
    # （macd_rsi(rsi_filter=70.0): trades=56, dsr=0.970, dd=-0.183, sharpe=1.414,
    # champion=1.286）が1件出ることを事前に確認済み（決定論的・再現性確認済み）。
    # 単なる合成データではなく実際のシグナルが出るよう、port.add_technical_indicators
    # には本物の実装を使う（旧: 恒等関数だったため bb/macd/rsi/atr 依存のルールが
    # 一切シグナルを出せず、合格経路が実質テストされていなかった）。
    _PASSING_SYMBOLS = ["SYM_0", "SYM_1", "SYM_2"]
    _PASSING_BATCH_KWARGS = {"budget": 8, "n_windows": 6, "seed": 1}
    _PASSING_DATA_PERIODS = 700
    _PASSING_DATA_TREND = 0.002
    _PASSING_DATA_VOL = 0.015
    _PASSING_DATA_SEED_BASE = 1
    # #628当初は「今日」を終端とする営業日レンジで合成データを生成していたが、
    # run_factory_batch側もdatetime.now()でstart/end文字列を計算しており、
    # 暦日ベースのウィンドウ境界と営業日のみのデータ点が噛み合うかどうかが
    # 実行日の曜日次第でわずかに変動し、PBOがちょうど0.50のしきい値付近を
    # 跨いで合格件数が0になる（=このテストが落ちる）ことがあった
    # （2026-08-30(日)にローカル・CI双方で再現・確認済み）。
    # 「今日」への依存自体を無くし、以前実際に合格することを確認済みの日付
    # (2026-08-29、develop上のCIで合格実績あり)へ凍結することで解消する。
    #
    # 注意: 2026-08-29自体も土曜（非営業日）であり、暦日ベースの境界と
    # 営業日データの「ズレ」そのものが無くなったわけではない。このズレが
    # たまたまPBO<=0.50側に落ちる1点にピン留めしただけである。将来
    # _PASSING_DATA_PERIODS・budget・symbols数などを変更した場合、
    # 同じ理由で再びこの固定値でも閾値をまたぐ可能性はゼロではない
    # （その場合はここを別の実際に合格する日付へ張り替えること）。
    _FROZEN_NOW = datetime(2026, 8, 29)

    def _fake_port(self):
        """本物の add_technical_indicators を使い、実際に合格候補が出る合成データを返す。

        データは _FROZEN_NOW を終端とする営業日レンジで生成する（実行日の
        カレンダー日付には一切依存しないため、いつ実行しても結果は同じになる）。

        重要: このメソッドを使う全テストは、必ず
        `@patch("src.backtest.factory.datetime")` を併用し
        `mock_datetime.now.return_value = self._FROZEN_NOW` を設定すること。
        片方だけ凍結すると run_factory_batch 側の start/end 計算だけが
        実行日依存のまま残り、このクラスで一度直したのと同じ曜日依存の
        flaky が静かに再発する。
        """
        seeds = {
            symbol: self._PASSING_DATA_SEED_BASE + i
            for i, symbol in enumerate(self._PASSING_SYMBOLS)
        }
        frozen_now = self._FROZEN_NOW

        def _ohlcv_ending_today(seed):
            rng = np.random.default_rng(seed)
            end = pd.Timestamp(frozen_now).normalize()
            dates = pd.bdate_range(end=end, periods=self._PASSING_DATA_PERIODS)
            trend, vol = self._PASSING_DATA_TREND, self._PASSING_DATA_VOL
            close = 100 * np.exp(np.cumsum(rng.normal(trend, vol, len(dates))))
            return pd.DataFrame(
                {
                    "Open": close * (1 + rng.normal(0, 0.003, len(dates))),
                    "High": close * (1 + abs(rng.normal(0, vol / 2, len(dates)))),
                    "Low": close * (1 - abs(rng.normal(0, vol / 2, len(dates)))),
                    "Close": close,
                    # 全額投入（約1万株）が出来高の大半を占めて動的スリッページ（#1244）で
                    # 合格候補が消えないよう、出来高は流動性のある銘柄の桁にする
                    "Volume": rng.integers(1_000_000, 50_000_000, len(dates)).astype(float),
                },
                index=dates,
            )

        def _download(ticker, start=None, end=None):
            for symbol, seed in seeds.items():
                if ticker.startswith(symbol):
                    return _ohlcv_ending_today(seed)
            raise AssertionError(f"想定外のticker: {ticker}")

        port = MagicMock()
        port.download.side_effect = _download
        port.add_technical_indicators.side_effect = add_technical_indicators
        return port

    @patch("src.backtest.factory.datetime")
    @patch("src.backtest.factory.FACTORY_CLAUDE_RULEGEN_ENABLED", False)
    @patch("src.backtest.factory.review_hypothesis", return_value=None)
    # apply_gate は factory_gate.py へ切り出したため、ゲート判定側の閾値は
    # factory_gate の名前空間で patch する必要がある。factory 側の同名定数は
    # run_factory_batch のチャンピオンプール選抜が読むため両方を差し替える。
    @patch("src.backtest.factory.FACTORY_GATE_MIN_EFFECTIVE_SYMBOLS", 1)
    @patch("src.backtest.factory_gate.FACTORY_GATE_MIN_EFFECTIVE_SYMBOLS", 1)
    # 3 銘柄の合成データでは統計的な有意性（DSR・チャンピオン差の検定）に届かない。
    # ここで検証するのは「合格した候補が記録・レポート・レビューに流れる経路」であり、
    # ゲートの統計的な正しさは test_factory_gate_classification.py が担う。
    @patch("src.backtest.factory_gate.FACTORY_GATE_MIN_DSR", 0.0)
    @patch("src.backtest.factory_gate.FACTORY_GATE_CHAMPION_MIN_Z", float("-inf"))
    @patch("src.backtest.factory.save_factory_run")
    @patch("src.backtest.factory.count_factory_runs", return_value=0)
    @patch("src.backtest.factory.load_factory_hashes", return_value=set())
    @patch("src.backtest.factory.get_backtest_data_port")
    def test_batch_evaluates_and_records_candidates(
        self, mock_port, mock_hashes, mock_count, mock_save, mock_review, mock_datetime
    ):
        mock_datetime.now.return_value = self._FROZEN_NOW
        mock_port.return_value = self._fake_port()

        with tempfile.TemporaryDirectory() as tmp:
            with patch("src.backtest.factory_report.get_results_dir", return_value=tmp):
                result = run_factory_batch(
                    market="jp",
                    symbols=self._PASSING_SYMBOLS,
                    review_port=InMemoryTextReviewPort(),
                    **self._PASSING_BATCH_KWARGS,
                )

                self.assertEqual(len(result.candidates), self._PASSING_BATCH_KWARGS["budget"])
                # 候補は全件 DB 記録される
                self.assertEqual(mock_save.call_count, self._PASSING_BATCH_KWARGS["budget"])
                # DSR は日次リターンが得られた候補には必ず付与され、得られない候補は
                # 算出不能（NaN）としてゲートで不合格になる
                for ev in result.candidates:
                    self.assertEqual(math.isnan(ev.dsr), ev.portfolio_returns is None)
                    if ev.portfolio_returns is None:
                        self.assertFalse(ev.gate_passed)
                # 合格経路が実際に実行されていることを検証する（#628）
                self.assertGreater(len(result.passed), 0)
                # 合格仮説にはレポートが書かれている
                for ev in result.passed:
                    self.assertIsNotNone(ev.report_path)
                    self.assertTrue(os.path.exists(ev.report_path))

    @patch("src.backtest.factory.save_factory_run")
    @patch("src.backtest.factory.count_factory_runs", return_value=0)
    @patch("src.backtest.factory.load_factory_hashes", return_value=set())
    @patch("src.backtest.factory.get_backtest_data_port")
    def test_batch_raises_without_symbol_data(self, mock_port, mock_hashes, mock_count, mock_save):
        # 全銘柄が取れない回は空の結果を返さず例外にする（#1284）
        port = MagicMock()
        port.download.return_value = None
        mock_port.return_value = port

        with self.assertRaises(RuntimeError):
            run_factory_batch(
                market="jp",
                symbols=["AAA"],
                budget=3,
                seed=1,
                review_port=InMemoryTextReviewPort(),
            )

        mock_save.assert_not_called()

    @patch("src.backtest.factory.get_backtest_data_port")
    def test_load_symbol_data_keeps_symbols_that_were_fetched(self, mock_port):
        # 一部の銘柄だけ取れない回は、取れた銘柄で評価を続ける（#1284）
        good = pd.DataFrame(
            {"Close": np.linspace(100, 120, 400)},
            index=pd.bdate_range(end="2026-08-28", periods=400),
        )

        def _download(ticker, start=None, end=None):
            if ticker.startswith("BAD"):
                raise ConnectionError("fetch failed")
            if ticker.startswith("NONE"):
                return None
            return good

        port = MagicMock()
        port.download.side_effect = _download
        port.add_technical_indicators.side_effect = lambda df, warmup=None: df
        mock_port.return_value = port

        data = _load_symbol_data("jp", ["GOOD", "BAD", "NONE"], "2025-06-01", "2026-08-28")

        self.assertEqual(list(data), ["GOOD"])

    @patch("src.backtest.factory.datetime")
    @patch("src.backtest.factory.FACTORY_CLAUDE_RULEGEN_ENABLED", False)
    # apply_gate は factory_gate.py へ切り出したため、ゲート判定側の閾値は
    # factory_gate の名前空間で patch する必要がある。factory 側の同名定数は
    # run_factory_batch のチャンピオンプール選抜が読むため両方を差し替える。
    @patch("src.backtest.factory.FACTORY_GATE_MIN_EFFECTIVE_SYMBOLS", 1)
    @patch("src.backtest.factory_gate.FACTORY_GATE_MIN_EFFECTIVE_SYMBOLS", 1)
    # 3 銘柄の合成データでは統計的な有意性（DSR・チャンピオン差の検定）に届かない。
    # ここで検証するのは「合格した候補が記録・レポート・レビューに流れる経路」であり、
    # ゲートの統計的な正しさは test_factory_gate_classification.py が担う。
    @patch("src.backtest.factory_gate.FACTORY_GATE_MIN_DSR", 0.0)
    @patch("src.backtest.factory_gate.FACTORY_GATE_CHAMPION_MIN_Z", float("-inf"))
    @patch("src.backtest.factory.review_hypothesis")
    @patch("src.backtest.factory.save_factory_run")
    @patch("src.backtest.factory.count_factory_runs", return_value=0)
    @patch("src.backtest.factory.load_factory_hashes", return_value=set())
    @patch("src.backtest.factory.get_backtest_data_port")
    def test_batch_calls_review_only_for_passed_hypotheses(
        self, mock_port, mock_hashes, mock_count, mock_save, mock_review, mock_datetime
    ):
        mock_datetime.now.return_value = self._FROZEN_NOW
        mock_port.return_value = self._fake_port()
        mock_review.return_value = None

        with tempfile.TemporaryDirectory() as tmp:
            with patch("src.backtest.factory_report.get_results_dir", return_value=tmp):
                result = run_factory_batch(
                    market="jp",
                    symbols=self._PASSING_SYMBOLS,
                    review_port=InMemoryTextReviewPort(),
                    **self._PASSING_BATCH_KWARGS,
                )

        # 合格経路が実際に実行されていることを検証する（#628: result.passed が常に
        # 空だと call_count の 0 == 0 比較で自明に真になってしまっていた）
        self.assertGreater(len(result.passed), 0)
        self.assertEqual(mock_review.call_count, len(result.passed))
        # 合成ルートが注入したポートがレビューへそのまま渡ること（#741）
        for call in mock_review.call_args_list:
            self.assertIsInstance(call.kwargs["review_port"], InMemoryTextReviewPort)

    @patch("src.backtest.factory.datetime")
    @patch("src.backtest.factory.FACTORY_CLAUDE_RULEGEN_ENABLED", False)
    # apply_gate は factory_gate.py へ切り出したため、ゲート判定側の閾値は
    # factory_gate の名前空間で patch する必要がある。factory 側の同名定数は
    # run_factory_batch のチャンピオンプール選抜が読むため両方を差し替える。
    @patch("src.backtest.factory.FACTORY_GATE_MIN_EFFECTIVE_SYMBOLS", 1)
    @patch("src.backtest.factory_gate.FACTORY_GATE_MIN_EFFECTIVE_SYMBOLS", 1)
    # 3 銘柄の合成データでは統計的な有意性（DSR・チャンピオン差の検定）に届かない。
    # ここで検証するのは「合格した候補が記録・レポート・レビューに流れる経路」であり、
    # ゲートの統計的な正しさは test_factory_gate_classification.py が担う。
    @patch("src.backtest.factory_gate.FACTORY_GATE_MIN_DSR", 0.0)
    @patch("src.backtest.factory_gate.FACTORY_GATE_CHAMPION_MIN_Z", float("-inf"))
    @patch("src.backtest.factory.review_hypothesis", return_value=None)
    @patch("src.backtest.factory.save_factory_run")
    @patch("src.backtest.factory.count_factory_runs", return_value=0)
    @patch("src.backtest.factory.load_factory_hashes", return_value=set())
    @patch("src.backtest.factory.get_backtest_data_port")
    def test_review_none_still_writes_report(
        self, mock_port, mock_hashes, mock_count, mock_save, mock_review, mock_datetime
    ):
        # review_hypothesis はグレースフルデグラデーション契約により失敗時 None を返す
        # （例外を投げない）。None が返ってもレポート書き込みは通常通り完了する。
        mock_datetime.now.return_value = self._FROZEN_NOW
        mock_port.return_value = self._fake_port()

        with tempfile.TemporaryDirectory() as tmp:
            with patch("src.backtest.factory_report.get_results_dir", return_value=tmp):
                result = run_factory_batch(
                    market="jp",
                    symbols=self._PASSING_SYMBOLS,
                    review_port=InMemoryTextReviewPort(),
                    **self._PASSING_BATCH_KWARGS,
                )

            # 合格経路が実際に実行されていることを検証する（#628）。
            # tempdir が生きている間にファイル存在チェックまで行う（#628調査中に
            # 発見: 元のコードは tempdir を抜けた後に os.path.exists していたため、
            # result.passed が常に空だった旧実装ではこのバグも顕在化していなかった）。
            self.assertGreater(len(result.passed), 0)
            for evaluation in result.passed:
                self.assertIsNotNone(evaluation.report_path)
                self.assertTrue(os.path.exists(evaluation.report_path))
                with open(evaluation.report_path, encoding="utf-8") as f:
                    report = json.load(f)
                self.assertIsNone(report["review"])


if __name__ == "__main__":
    unittest.main()


class TestReportProvenance(unittest.TestCase):
    """レポート産地情報のテスト（#703）

    ローカル/テスト実行の成果物が本番候補として Issue 起票された事故
    （#644/#645/#646/#649）の再発防止。判定の主軸は呼び出し経路であり環境の推測ではない。
    """

    def _make_evaluation(self) -> FactoryEvaluation:
        return FactoryEvaluation(
            hypothesis=FactoryHypothesis(rule_spec=_ATOMIC_SPEC, market="jp"),
            sharpe_ratio=1.5,
            dsr=0.96,
            pbo=0.2,
            num_trades=40,
            max_drawdown=-0.1,
            window_returns=[0.01] * 8,
            n_symbols=3,
        )

    def _write_and_load(self, **kwargs) -> dict:
        ev = self._make_evaluation()
        with tempfile.TemporaryDirectory() as tmp:
            with patch("src.backtest.factory_report.get_results_dir", return_value=tmp):
                path = write_report(
                    ev, champion_sharpe=1.0, period=("2024-01-01", "2026-01-01"), **kwargs
                )
            with open(path, encoding="utf-8") as f:
                return json.load(f)

    def test_direct_call_is_marked_unknown(self):
        """write_report を直接呼ぶ経路（テスト等）は source=unknown になる。

        これが 2026-08-13 の事故（テストが実ディレクトリへレポートを書き落とし、
        intake が本番候補として起票した）を弾く主軸の判定。
        """
        report = self._write_and_load()

        self.assertEqual(report["provenance"]["source"], "unknown")
        self.assertIsNone(report["provenance"]["batch_run_id"])

    def test_batch_run_id_marks_source_as_batch(self):
        report = self._write_and_load(batch_run_id="test-run-id", symbol_universe_size=120)

        self.assertEqual(report["provenance"]["source"], "batch")
        self.assertEqual(report["provenance"]["batch_run_id"], "test-run-id")
        self.assertEqual(report["provenance"]["symbol_universe_size"], 120)

    def test_provenance_records_environment_facts(self):
        """診断用の環境情報が揃っていること（判定の主軸ではない）。"""
        report = self._write_and_load(batch_run_id="test-run-id", symbol_universe_size=120)
        prov = report["provenance"]

        self.assertIn("in_container", prov)
        self.assertIsInstance(prov["in_container"], bool)
        self.assertTrue(prov["hostname"])
        self.assertIn("image_version", prov)

    def test_schema_version_stays_1(self):
        """provenance は追加フィールドであり schema_version は据え置く。

        IssueAgent の intake は schema_version != 1 を invalid として弾くため、
        ここを上げると既存の intake が全レポートを拒否する。
        """
        report = self._write_and_load(batch_run_id="test-run-id")

        self.assertEqual(report["schema_version"], 1)

    def test_in_container_reflects_dockerenv(self):
        with patch("src.backtest.factory_report.os.path.exists", return_value=True):
            self.assertTrue(factory_report._running_in_container())
        with patch("src.backtest.factory_report.os.path.exists", return_value=False):
            self.assertFalse(factory_report._running_in_container())
