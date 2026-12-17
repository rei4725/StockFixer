"""
戦略ファクトリー Phase 1（#369）

夜間にルール組合せ仮説をサンプリングし、窓分割バックテストで評価して
過学習ゲート（DSR / PBO / 取引数 / DD / 対チャンピオン改善）を通った仮説のみ
results/factory/reports/ へ不変 JSON レポートを出力する。

GitHub への Issue 起票は IssueAgent 側（--factory-intake）の責務であり、
本モジュールは GitHub トークンを一切扱わない。
"""

from __future__ import annotations

import json
import math
import os
import shutil
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from config.settings import (
    FACTORY_CLAUDE_RULEGEN_ENABLED,
    FACTORY_GATE_MAX_PBO,
    FACTORY_GATE_MIN_EFFECTIVE_SYMBOLS,
    FACTORY_GATE_MIN_TRADES_PER_SYMBOL,
)
from src.backtest.backtester import Backtester
from src.backtest.claude_rule_generator import generate_claude_hypotheses
from src.backtest.data_port import get_backtest_data_port
from src.backtest.factory_aggregation import SymbolMetrics
from src.backtest.factory_evaluation import build_evaluation

# apply_gate は factory_gate.py へ切り出したが、既存の
# `from src.backtest.factory import apply_gate` を維持するため再エクスポートする。
from src.backtest.factory_gate import apply_gate, portfolio_dsr  # noqa: F401
from src.backtest.factory_report import write_report

# 探索空間とサンプラーは factory_sampling.py へ切り出したが、既存の
# `from src.backtest.factory import sample_hypotheses` を維持するため再エクスポートする。
from src.backtest.factory_sampling import (  # noqa: F401
    _PARAM_GRID,
    _RULE_CLASSES,
    canonical_rule_spec,
    control_hypotheses,
    sample_hypotheses,
)
from src.backtest.hypothesis_review import review_hypothesis
from src.backtest.metrics import probability_of_backtest_overfitting
from src.backtest.rules import AndRule, OrRule, TradingRule
from src.backtest.sandbox_executor import prepare_sandbox_data
from src.backtest.slippage import make_slippage_fn
from src.backtest.types import FactoryBatchResult, FactoryEvaluation, FactoryHypothesis
from src.domain.ports import TextReviewPort
from src.domain.split_steps import pending_split_steps, warmup_after_steps
from src.utils.data_path_utils import get_ticker
from src.utils.db import (
    count_factory_runs,
    load_factory_hashes,
    load_factory_specs,
    save_factory_run,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ゲート閾値は config/settings.py（FACTORY_GATE_*）で定義し env 上書き可能

_MIN_SYMBOL_ROWS = 100

# 指標の助走（ウォームアップ）区間が評価期間に混入しないための前倒しダウンロード日数（#629）。
# 探索空間の最長ウィンドウ（volume_breakout の breakout_window=40 / ema_momentum の
# slow_window=50 等、トレーディング日数）に、週末・祝日を考慮した安全マージンを載せた
# カレンダー日数。
_WARMUP_CALENDAR_DAYS = 120

# 週足・月足の列を暖めるために、評価の始まりより前から読む暦の日数（#3531）。
# 本番の特徴量の道（market_data/pipeline.py の _MTF_WARMUP_DAYS、#2363）と同じ深さ。
_MTF_WARMUP_CALENDAR_DAYS = 5 * 365


# ---------------------------------------------------------------------------
# ルール構築
# ---------------------------------------------------------------------------


_SANDBOX_ENV_FLAG = "STOCKFIXER_SANDBOX"


def build_rule(spec: dict) -> TradingRule:
    """rule_spec（再帰構造）から TradingRule インスタンスを構築する。"""
    spec_type = spec.get("type")
    if spec_type == "atomic":
        rule_name = spec["rule"]
        if rule_name not in _RULE_CLASSES:
            raise ValueError(f"未知のルール名: {rule_name}")
        return _RULE_CLASSES[rule_name](**(spec.get("params") or {}))
    if spec_type in ("and", "or"):
        children = [build_rule(s) for s in spec.get("rules", [])]
        if len(children) < 2:
            raise ValueError(f"合成ルールには2つ以上の子が必要: {spec}")
        return AndRule(children) if spec_type == "and" else OrRule(children)
    if spec_type == "generated_code":
        if os.environ.get(_SANDBOX_ENV_FLAG) != "1":
            raise RuntimeError(
                "generated_code スペックはサンドボックスコンテナ内でのみ構築できます"
                f"（環境変数 {_SANDBOX_ENV_FLAG}=1 が必要）。信頼された本体プロセスから"
                "未検証の生成コードをexecすることを防ぐガードです。"
            )
        return _build_generated_rule(spec)
    raise ValueError(f"未知の spec type: {spec_type}")


def _build_generated_rule(spec: dict) -> TradingRule:
    """generated_code spec からクラスをexecして TradingRule インスタンスを構築する。

    呼び出し元（build_rule）がサンドボックス環境変数を検証済みであることが前提。
    """
    source_code = spec["source_code"]
    class_name = spec["class_name"]
    namespace: dict = {}
    exec(compile(source_code, "<generated_rule>", "exec"), namespace)  # nosec B102
    if class_name not in namespace:
        raise ValueError(f"生成コードにクラス '{class_name}' が見つかりません")
    rule_cls = namespace[class_name]
    return rule_cls()


# ---------------------------------------------------------------------------
# 評価
# ---------------------------------------------------------------------------


def _load_symbol_data(
    market: str, symbols: list[str], start: str, end: str
) -> dict[str, pd.DataFrame]:
    """銘柄ごとに OHLCV + テクニカル指標を1回だけ取得する。

    指標（EMA/MACD/出来高ブレイクアウト等）の助走区間が評価期間 [start, end) に
    混入すると評価値がデータ取得開始日に依存してしまうため、start より
    _WARMUP_CALENDAR_DAYS 日前からダウンロードして指標を計算する（#629）。

    返す表は助走の行を残したままにする。ルールが generate_signal の中で自分で
    計算する指標（窓が 12/26 でない EMA・出来高ブレイクアウトの rolling）にも
    助走を効かせるため、evaluate_hypothesis が助走込みの表でシグナルを作り、
    eval_start で評価期間へ切る（#3493）。行数の下限は評価期間側の行で数える。

    週足・月足の列は、本番の特徴量と同じく start の _MTF_WARMUP_CALENDAR_DAYS 日前
    からの足で暖める（#3531）。取得は1回のまま始まりだけを前へずらし、
    _WARMUP_CALENDAR_DAYS より前の足は暖めの足として渡すだけで表の行にはしない。
    """
    port = get_backtest_data_port()
    eval_start = pd.Timestamp(start)
    warmup_ts = eval_start - pd.Timedelta(days=_WARMUP_CALENDAR_DAYS)
    fetch_start = (eval_start - pd.Timedelta(days=_MTF_WARMUP_CALENDAR_DAYS)).strftime("%Y-%m-%d")

    data: dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        try:
            raw = port.download(get_ticker(market, symbol), start=fetch_start, end=end)
            if raw is None or raw.empty:
                logger.warning("データ不足のためスキップ: %s/%s", market, symbol)
                continue
            df = raw[raw.index >= warmup_ts]
            if df.empty:
                logger.warning("データ不足のためスキップ: %s/%s", market, symbol)
                continue
            mtf_bars = warmup_after_steps(raw[raw.index < warmup_ts].dropna(subset=["Close"]), df)
            df = port.add_technical_indicators(df, warmup=mtf_bars)
            df = df.dropna(subset=["Close"])
            # 窓は市場の営業日で数える（#3523）
            steps = pending_split_steps(df, df.index[-1], market=market) if not df.empty else []
            if steps:
                # 記録待ちの分割の偽の上げ下げで成績を数えない（#3345）
                logger.warning(
                    "記録待ちの分割の段差があるためスキップ: %s/%s（段差 %s）",
                    market,
                    symbol,
                    ", ".join(f"{day} 比 {ratio:.3f}" for day, ratio in steps),
                )
                continue
            if int((df.index >= eval_start).sum()) < _MIN_SYMBOL_ROWS:
                logger.warning("データ不足のためスキップ: %s/%s", market, symbol)
                continue
            data[symbol] = df
        except Exception:
            logger.warning("データ取得失敗のためスキップ: %s/%s", market, symbol, exc_info=True)
    return data


def _window_bounds(start: str, end: str, n_windows: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """[start, end] を n_windows 個の連続期間に等分割する。"""
    ts = pd.date_range(start=start, end=end, periods=n_windows + 1)
    return [(ts[i], ts[i + 1]) for i in range(n_windows)]


def _make_backtester(
    market: str,
    initial_cash: float,
    fee_rate: float,
    slippage: float,
    stop_loss_pct: Optional[float],
    dynamic_slippage: bool = True,
) -> Backtester:
    # market は単元株数（jp=100・us=1）を本番の発注と揃えるために渡す（#978）
    # 市場インパクトはパイプラインと同じ make_slippage_fn() の既定で数える（#1244）
    return Backtester(
        model_manager=None,
        signal_generator=None,
        data_loader=None,
        start_date=None,
        end_date=None,
        market=market,
        symbol="",
        initial_cash=initial_cash,
        fee_rate=fee_rate,
        slippage=slippage,
        stop_loss_pct=stop_loss_pct,
        take_profit_pct=None,
        position_sizing="full",
        slippage_fn=make_slippage_fn() if dynamic_slippage else None,
        # 生成したルールは本番ではルールの発注（rule_execution の成行）で動くため、
        # 指値の判定を当てない（#1418）
        limit_order_fill=False,
    )


def _evaluated_hashes(market: str, lookback_years: int) -> set[str]:
    """重複排除に使う「評価済み」ハッシュ集合を返す。

    保存ハッシュだけでは足りない。AND/OR の子が非整列のまま保存された行は
    正準形と別ハッシュになっており、そのままではサンプラーが同じ戦略を
    もう一度引いてしまう（台帳 893 件のうち 189 組がこれで二重評価された）。
    保存スペックを正規化して再計算したハッシュも足した和集合を返す。
    """
    hashes = set(load_factory_hashes())
    for stored_market, spec_json in load_factory_specs():
        if stored_market != market:
            continue
        try:
            spec = json.loads(spec_json)
        except (TypeError, ValueError):
            logger.warning("[factory] spec_json を解釈できないため重複排除から除外します")
            continue
        hypothesis = FactoryHypothesis(canonical_rule_spec(spec), stored_market, lookback_years)
        hashes.add(hypothesis.hypothesis_hash)
    return hashes


def _nullable(value: float) -> Optional[float]:
    """NaN を None に落とす（DB に NaN を書かないため）。"""
    return None if math.isnan(value) else value


def evaluate_hypothesis(
    hypothesis: FactoryHypothesis,
    data_by_symbol: dict[str, pd.DataFrame],
    windows: list[tuple[pd.Timestamp, pd.Timestamp]],
    initial_cash: float = 1_000_000,
    fee_rate: float = 0.001,
    slippage: float = 0.001,
    stop_loss_pct: Optional[float] = 0.07,
    min_trades_per_symbol: Optional[int] = None,
    dynamic_slippage: bool = True,
    eval_start: Optional[pd.Timestamp] = None,
) -> FactoryEvaluation:
    """1仮説を全銘柄 × 全期間 + 窓別に評価する。

    - eval_start: 渡すと、data_by_symbol の表は助走の行を含むとみなし、シグナルを
      助走込みの表で作ってから、表とシグナルを eval_start 以後に切って売買を数える
      （#3493）。None なら渡された表をそのまま評価期間として使う（サンドボックスも
      評価の始まりの無い古い形の窓のファイルではこちら。#3505）。

    - 全期間メトリクス: 銘柄あたり最低取引数を満たす銘柄のみで集計する（#625）。
      取引が 2 回だけの銘柄は Sharpe が発散するため、混ぜると平均が壊れる。
    - 窓別リターン: 各窓を独立にシミュレーションし全銘柄で平均する。
      こちらは意図的にフィルタしない。PBO はバッチ単位の診断指標であり
      apply_gate の判定に使われないため、母数を変えると PBO の意味が変わる。
    """
    if min_trades_per_symbol is None:
        min_trades_per_symbol = FACTORY_GATE_MIN_TRADES_PER_SYMBOL
    rule = build_rule(hypothesis.rule_spec)
    backtester = _make_backtester(
        hypothesis.market, initial_cash, fee_rate, slippage, stop_loss_pct, dynamic_slippage
    )

    symbol_rows: list[SymbolMetrics] = []
    window_returns_by_symbol: list[list[float]] = []
    equity_by_symbol: dict[str, pd.Series] = {}

    for symbol, full_df in data_by_symbol.items():
        try:
            # ルールの自前の指標にも助走を効かせるため、切る前の表でシグナルを作る
            full_signal = rule.generate_signal(full_df)
            if eval_start is None:
                df, signal = full_df, full_signal
            else:
                in_eval = full_df.index >= eval_start
                df, signal = full_df.loc[in_eval], full_signal.loc[in_eval]
            if int((signal == 1).sum()) == 0:
                window_returns_by_symbol.append([0.0] * len(windows))
                continue

            _, metrics = backtester.simulate_trading(df, signal, collect_equity=True)
            equity = metrics.get("equity_curve")
            if equity is not None and not equity.empty:
                equity_by_symbol[symbol] = equity
            symbol_rows.append(
                SymbolMetrics(
                    symbol=symbol,
                    num_trades=int(metrics.get("num_trades", 0) or 0),
                    sharpe_ratio=float(metrics.get("sharpe_ratio", 0.0) or 0.0),
                    sharpe_per_trade=float(metrics.get("sharpe_per_trade", 0.0) or 0.0),
                    win_rate=float(metrics.get("win_rate", 0.0) or 0.0),
                    total_return=float(metrics.get("total_return", 0.0) or 0.0),
                    max_drawdown=float(metrics.get("max_drawdown", 0.0) or 0.0),
                    trade_returns=list(metrics.get("trade_returns", []) or []),
                )
            )

            sym_window_returns = []
            for w_start, w_end in windows:
                mask = (df.index >= w_start) & (df.index < w_end)
                w_df, w_sig = df.loc[mask], signal.loc[mask]
                if len(w_df) < 5 or int((w_sig == 1).sum()) == 0:
                    sym_window_returns.append(0.0)
                    continue
                _, w_metrics = backtester.simulate_trading(w_df, w_sig)
                sym_window_returns.append(float(w_metrics.get("total_return", 0.0) or 0.0))
            window_returns_by_symbol.append(sym_window_returns)
        except Exception:
            logger.warning(
                "仮説評価失敗（銘柄スキップ）: %s [%s]",
                hypothesis.label,
                symbol,
                exc_info=True,
            )

    window_returns = (
        np.mean(np.asarray(window_returns_by_symbol, dtype=float), axis=0).tolist()
        if window_returns_by_symbol
        else [0.0] * len(windows)
    )
    # 集計・ポートフォリオ指標（ゲートの Sharpe / DD / 日次リターン）の組み立ては
    # 合成戦略の分類テストと共通の build_evaluation に一本化している
    return build_evaluation(
        hypothesis,
        symbol_rows,
        equity_by_symbol,
        initial_cash=initial_cash,
        min_trades_per_symbol=min_trades_per_symbol,
        n_symbols=len(data_by_symbol),
        window_returns=window_returns,
    )


# ---------------------------------------------------------------------------
# バッチ実行（orchestration から呼ばれるエントリ）
# ---------------------------------------------------------------------------


def run_factory_batch(
    market: str,
    symbols: list[str],
    budget: int = 10,
    lookback_years: int = 2,
    n_windows: int = 8,
    seed: Optional[int] = None,
    *,
    review_port: TextReviewPort,
) -> FactoryBatchResult:
    """夜間バッチ1回分: サンプリング → 評価 → ゲート → 記録 → レポート出力。

    symbols は呼び出し元（orchestration）が load_target_symbols() 等で注入する。
    review_port（Claude 生成候補と仮説レビューが使う LLM ポート）も同様に注入する（#741）。

    本関数だけが batch_run_id を払い出し、レポートの産地情報として write_report に渡す（#703）。
    write_report を直接呼ぶ経路には batch_run_id が渡らないため provenance.source は
    "unknown" となり、IssueAgent の intake が起票を拒否する。
    """
    batch_run_id = str(uuid.uuid4())
    logger.info("[factory] バッチ開始: batch_run_id=%s 銘柄数=%d", batch_run_id, len(symbols))
    end = datetime.now().strftime("%Y-%m-%d")
    start = (datetime.now() - timedelta(days=int(lookback_years * 365))).strftime("%Y-%m-%d")
    if seed is None:
        seed = int(datetime.now().strftime("%Y%m%d"))

    existing = _evaluated_hashes(market, lookback_years)
    candidates = sample_hypotheses(
        market, budget, existing, seed=seed, lookback_years=lookback_years
    )
    controls = control_hypotheses(market, lookback_years=lookback_years)
    batch = controls + candidates
    logger.info(
        "[factory] バッチ開始: market=%s 候補=%d 対照=%d 期間=%s〜%s",
        market,
        len(candidates),
        len(controls),
        start,
        end,
    )

    data = _load_symbol_data(market, symbols, start, end)
    result = FactoryBatchResult(market=market)
    if not data:
        # 全銘柄が取れない回を「評価0」の成功にせず、失敗としてジョブに返す（#1284）
        raise RuntimeError(
            f"[factory] 有効な銘柄データがないため中止: market={market} 銘柄数={len(symbols)}"
        )

    windows = _window_bounds(start, end, n_windows)
    eval_start = pd.Timestamp(start)
    evaluations = [evaluate_hypothesis(h, data, windows, eval_start=eval_start) for h in batch]

    claude_evaluations: list[FactoryEvaluation] = []
    if FACTORY_CLAUDE_RULEGEN_ENABLED:
        pre_champion = select_champion(evaluations)
        pre_champion_sharpe = (
            pre_champion.portfolio_sharpe_ratio if pre_champion is not None else float("nan")
        )
        # 組み込みの仮説と同じ助走の条件で比べるため、助走込みの表と評価の始まりを渡す（#3505）
        shared_data_dir, windows_file = prepare_sandbox_data(data, windows, eval_start=eval_start)
        try:
            claude_evaluations = generate_claude_hypotheses(
                market,
                pre_champion_sharpe,
                shared_data_dir,
                windows_file,
                review_port=review_port,
            )
            evaluations.extend(claude_evaluations)
        finally:
            shutil.rmtree(shared_data_dir, ignore_errors=True)
            Path(windows_file).unlink(missing_ok=True)

    # PBO: バッチ全体（対照込み）の窓別リターン行列 (W, N)
    matrix = np.asarray([e.window_returns for e in evaluations], dtype=float).T
    batch_pbo = probability_of_backtest_overfitting(
        matrix, n_splits=min(10, n_windows - (n_windows % 2))
    )

    # DSR: n_trials は累計評価数（過去全試行 + 今夜の候補数、Claude生成候補を含む）
    n_trials = count_factory_runs() + len(candidates) + len(claude_evaluations)
    champion = select_champion(evaluations)
    champion_sharpe = champion.portfolio_sharpe_ratio if champion is not None else float("nan")
    if champion is None and controls:
        # 対照群が1件以上評価されたにもかかわらず全滅した場合、apply_gate は
        # champion_sharpe=NaN を fail-closed（不合格）として扱う（#627）。
        # 一晩探索が止まるが、最強のゲートが無言で外れて質の悪い仮説が
        # 通過するより安全側に倒す判断とする。
        logger.warning(
            "[factory] 対照群が全て有効銘柄数フィルタで除外されたため、"
            "今回のバッチは全候補を不合格（fail-closed）とします: 評価済み対照数=%d",
            len(controls),
        )

    for evaluation in evaluations:
        evaluation.pbo = float(batch_pbo)
        # DSR はポートフォリオ日次リターンで算出する（観測数は日数）
        evaluation.dsr = portfolio_dsr(evaluation, n_trials)
        if not evaluation.hypothesis.is_control:
            apply_gate(evaluation, champion)

    # PBO はバッチ単位の過学習診断。高ければログ警告（レポートにも注記される）。
    if not math.isnan(batch_pbo) and batch_pbo > FACTORY_GATE_MAX_PBO:
        logger.warning(
            "[factory] バッチPBO=%.3f > %.2f（選択過程の過学習リスク高）。"
            "合格レポートには警告を付与する。",
            batch_pbo,
            FACTORY_GATE_MAX_PBO,
        )

    # 記録 + レポート出力（候補のみ。逐次実行なので DuckDB 書き込み規約に適合）
    for evaluation in result_candidates(evaluations):
        if evaluation.gate_passed:
            review = review_hypothesis(evaluation, champion_sharpe, review_port=review_port)
            evaluation.report_path = write_report(
                evaluation,
                champion_sharpe,
                (start, end),
                review=review,
                batch_run_id=batch_run_id,
                symbol_universe_size=len(symbols),
            )
        save_factory_run(
            hypothesis_hash=evaluation.hypothesis.hypothesis_hash,
            market=market,
            spec_json=json.dumps(evaluation.hypothesis.rule_spec, ensure_ascii=False),
            sharpe_ratio=evaluation.sharpe_ratio,
            portfolio_sharpe_ratio=_nullable(evaluation.portfolio_sharpe_ratio),
            win_rate=evaluation.win_rate,
            num_trades=evaluation.num_trades,
            max_drawdown=evaluation.max_drawdown,
            portfolio_max_drawdown=_nullable(evaluation.portfolio_max_drawdown),
            total_return=evaluation.total_return,
            dsr=_nullable(evaluation.dsr),
            pbo=evaluation.pbo,
            gate_passed=evaluation.gate_passed,
            gate_reasons="; ".join(evaluation.gate_reasons) or None,
            report_path=evaluation.report_path,
        )

    result.evaluated = evaluations
    result.champion_sharpe = champion_sharpe
    result.pbo = float(batch_pbo)
    logger.info(
        "[factory] バッチ完了: market=%s 評価=%d 合格=%d champion_sharpe=%.3f pbo=%.3f",
        market,
        len(result.candidates),
        len(result.passed),
        champion_sharpe if not math.isnan(champion_sharpe) else float("nan"),
        batch_pbo if not math.isnan(batch_pbo) else float("nan"),
    )
    return result


def select_champion(evaluations: list[FactoryEvaluation]) -> Optional[FactoryEvaluation]:
    """対照群のうちポートフォリオ Sharpe が最大のものをチャンピオンとして返す。

    選抜条件は候補ゲートの有効銘柄数下限と揃える（#627）。ポートフォリオ Sharpe が
    算出できない対照は、別の指標で比べることにならないよう選抜から除く。
    該当が無ければ None（apply_gate は不合格に倒す）。
    """
    pool = [
        e
        for e in evaluations
        if e.hypothesis.is_control
        and e.n_effective_symbols >= FACTORY_GATE_MIN_EFFECTIVE_SYMBOLS
        and not math.isnan(e.portfolio_sharpe_ratio)
        and e.portfolio_returns is not None
    ]
    return max(pool, key=lambda e: e.portfolio_sharpe_ratio) if pool else None


def result_candidates(evaluations: list[FactoryEvaluation]) -> list[FactoryEvaluation]:
    """候補（非対照）の評価のみを返す。"""
    return [e for e in evaluations if not e.hypothesis.is_control]
