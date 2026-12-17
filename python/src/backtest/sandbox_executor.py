"""Claude生成ルールコードを Docker サンドボックスで隔離実行するオーケストレーター。

AST静的検査（高速フィルタ、主たる安全境界ではない）→ sandbox-runner への依頼
（runner が --network none・読み取り専用マウントのサンドボックスを起動する。
そこが主たる安全境界）の順で実行し、結果を既存の FactoryEvaluation 互換の形で返す。
本体は docker を直接実行せず、docker.sock も持たない。生成コード自体はこのモジュール内では
一切execしない（execするのはサンドボックスコンテナ内の scripts/sandbox_evaluate_rule.py）。
"""

from __future__ import annotations

import json
import os
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Optional

import pandas as pd

from config.settings import (
    FACTORY_GATE_MIN_TRADES_PER_SYMBOL,
    FACTORY_SANDBOX_RUNNER_URL,
    FACTORY_SANDBOX_SHARE_DIR,
    FACTORY_SANDBOX_SHARE_VOLUME,
    FACTORY_SANDBOX_TIMEOUT_SECONDS,
)
from src.backtest.ast_safety_check import check_source_safety
from src.backtest.types import FactoryEvaluation, FactoryHypothesis
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class SandboxRunResult:
    """サンドボックス実行1回分の結果。

    kind:
        "gate_evaluated" — 正常にバックテスト完了。evaluation を保持。
        "repairable"     — AST違反・実行時例外。repair_detail に修復用の情報。
                            ゲート判定結果はここに含まれない（別経路）。
        "infra_error"    — runner に届かない・断られた・タイムアウト・応答不正等、コード起因でない。

    environment_broken=True は、サンドボックスが入力（候補ソース・株価データ）を
    読めなかったことを表す。候補を替えても直らないため、呼び出し元はその晩の生成を
    打ち切ること（修復を Claude に依頼しても API を空費するだけ。#757）。
    """

    kind: str
    evaluation: Optional[FactoryEvaluation] = None
    repair_detail: Optional[str] = None
    infra_detail: Optional[str] = None
    environment_broken: bool = False


def _share_config() -> Optional[tuple[str, str]]:
    """共有ボリューム方式の設定 (本体内ディレクトリ, ボリューム名) を返す。未設定なら None。

    片方だけの設定は、一時ファイルをどこに置いてもサンドボックスから見えない誤設定のため
    例外にする（無言で bind mount 方式に落ちると #757 と同じ全滅が再発する）。
    """
    if FACTORY_SANDBOX_SHARE_DIR and FACTORY_SANDBOX_SHARE_VOLUME:
        return FACTORY_SANDBOX_SHARE_DIR, FACTORY_SANDBOX_SHARE_VOLUME
    if FACTORY_SANDBOX_SHARE_DIR or FACTORY_SANDBOX_SHARE_VOLUME:
        raise RuntimeError(
            "FACTORY_SANDBOX_SHARE_DIR と FACTORY_SANDBOX_SHARE_VOLUME は両方設定するか"
            "両方未設定にしてください（片方だけではサンドボックスに入力が渡りません）"
        )
    return None


def _workspace_dir() -> str:
    """サンドボックスに渡す一時ファイルを作る親ディレクトリ（共有ボリューム内）。"""
    config = _share_config()
    if config is None:
        raise RuntimeError(
            "サンドボックスは共有ボリューム方式だけです"
            "（FACTORY_SANDBOX_SHARE_DIR と FACTORY_SANDBOX_SHARE_VOLUME）"
        )
    return config[0]


def _rel_to_share(path: str) -> str:
    share_dir = _workspace_dir()
    rel = os.path.relpath(path, share_dir)
    if rel.startswith(".."):
        raise RuntimeError(f"サンドボックス入力が共有ディレクトリの外にあります: {path}")
    return rel.replace(os.sep, "/")


def _post_job(job: dict) -> dict:
    """sandbox-runner にジョブを送り、答えを返す。届かない・断られた・応答が不正なら RuntimeError。

    HTTP のタイムアウトは FACTORY_SANDBOX_TIMEOUT_SECONDS + 30 秒。サンドボックス自体の
    実際の制限時間は runner 側の SANDBOX_TIMEOUT_SECONDS が決める。
    """
    if not FACTORY_SANDBOX_RUNNER_URL:
        raise RuntimeError("FACTORY_SANDBOX_RUNNER_URL が未設定です")
    req = urllib.request.Request(
        FACTORY_SANDBOX_RUNNER_URL.rstrip("/") + "/run",
        data=json.dumps(job).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=FACTORY_SANDBOX_TIMEOUT_SECONDS + 30) as res:
            reply = json.loads(res.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise RuntimeError(
            f"sandbox-runner がジョブを断りました ({e.code}): "
            f"{e.read().decode('utf-8', 'replace')[:500]}"
        ) from e
    except (urllib.error.URLError, OSError) as e:
        raise RuntimeError(f"sandbox-runner に届きません: {e}") from e
    except ValueError as e:  # JSONDecodeError / UnicodeDecodeError
        raise RuntimeError(f"sandbox-runner の応答が JSON ではありません: {e}") from e
    if not isinstance(reply, dict) or not (
        reply.get("timeout") is True or {"returncode", "stdout", "stderr"} <= reply.keys()
    ):
        raise RuntimeError(f"sandbox-runner の応答が不正です: {str(reply)[:500]}")
    return reply


def _nan_if_none(value: Optional[float]) -> float:
    return float("nan") if value is None else float(value)


def _returns_from_payload(payload: Optional[dict]) -> Optional[pd.Series]:
    """サンドボックスが返したポートフォリオ日次リターンを Series に戻す（無ければ None）。"""
    if not payload:
        return None
    return pd.Series(
        [float(v) for v in payload["values"]],
        index=pd.to_datetime(payload["dates"]),
        dtype=float,
    )


def prepare_sandbox_data(
    data_by_symbol: dict[str, pd.DataFrame],
    windows: list[tuple[pd.Timestamp, pd.Timestamp]],
    eval_start: Optional[pd.Timestamp] = None,
) -> tuple[str, str]:
    """バッチ全体で使い回す共有データディレクトリ/windowsファイルを1回だけ作る。

    呼び出し元が一晩のバッチにつき1回だけ呼び、返り値のパスを
    run_sandboxed_evaluation に渡す。呼び出し元は使用後にディレクトリを
    削除する責務を持つ（tempfile.TemporaryDirectory 等で管理）。

    eval_start を渡すと、data_by_symbol は助走の行を含む表とみなし、windowsファイルを
    {"windows": [...], "eval_start": ...} の形で書く。サンドボックスは助走込みの表で
    シグナルを作ってから評価の始まり以後で売買を数える（#3505）。None なら従来どおり
    窓の list だけを書く。
    """
    workspace = _workspace_dir()
    data_dir = tempfile.mkdtemp(prefix="factory_sandbox_data_", dir=workspace)
    for symbol, df in data_by_symbol.items():
        df.to_parquet(os.path.join(data_dir, f"{symbol}.parquet"))

    windows_fd, windows_path = tempfile.mkstemp(
        prefix="factory_sandbox_windows_", suffix=".json", dir=workspace
    )
    raw = [[w[0].isoformat(), w[1].isoformat()] for w in windows]
    content: object = raw
    if eval_start is not None:
        content = {"windows": raw, "eval_start": pd.Timestamp(eval_start).isoformat()}
    with os.fdopen(windows_fd, "w", encoding="utf-8") as f:
        json.dump(content, f)

    return data_dir, windows_path


def run_sandboxed_evaluation(
    hypothesis: FactoryHypothesis,
    shared_data_dir: str,
    windows_file: str,
) -> SandboxRunResult:
    """1候補をAST検査 → sandbox-runner 経由でサンドボックスに評価させる。"""
    spec = hypothesis.rule_spec
    source_code = spec["source_code"]

    safety = check_source_safety(source_code)
    if not safety.passed:
        detail = "; ".join(f"{v.line}行目: {v.reason}" for v in safety.violations)
        return SandboxRunResult(kind="repairable", repair_detail=f"静的検査で拒否: {detail}")

    with tempfile.TemporaryDirectory(
        prefix="factory_sandbox_src_", dir=_workspace_dir()
    ) as src_dir:
        source_path = os.path.join(src_dir, "candidate.py")
        with open(source_path, "w", encoding="utf-8") as f:
            f.write(source_code)
        job = {
            "source_rel": _rel_to_share(source_path),
            "data_rel": _rel_to_share(shared_data_dir),
            "windows_rel": _rel_to_share(windows_file),
            "class_name": spec["class_name"],
            "rule_name": spec["rule_name"],
            "description": spec["description"],
            "market": hypothesis.market,
            "lookback_years": int(hypothesis.lookback_years),
            "min_trades_per_symbol": int(FACTORY_GATE_MIN_TRADES_PER_SYMBOL),
        }
        try:
            reply = _post_job(job)
        except RuntimeError as e:
            return SandboxRunResult(kind="infra_error", infra_detail=str(e))
        if reply.get("timeout"):
            return SandboxRunResult(
                kind="infra_error", infra_detail="サンドボックス実行がタイムアウトしました"
            )

        if reply["returncode"] not in (0, 1):
            return SandboxRunResult(
                kind="infra_error",
                infra_detail=(
                    f"サンドボックス異常終了 (code={reply['returncode']}): "
                    f"{reply['stderr'][-2000:]}"
                ),
            )

        try:
            payload = json.loads(reply["stdout"].strip().splitlines()[-1])
        except (json.JSONDecodeError, IndexError):
            return SandboxRunResult(
                kind="infra_error",
                infra_detail=f"サンドボックス出力の解析に失敗: {reply['stdout'][-2000:]}",
            )

        if payload.get("status") == "input_missing":
            # 候補のコードではなく受け渡しの問題。修復しても直らない（#757）
            return SandboxRunResult(
                kind="infra_error",
                infra_detail=f"サンドボックスが入力を読めません: {payload.get('detail', '')}",
                environment_broken=True,
            )

        if payload.get("status") == "error":
            return SandboxRunResult(
                kind="repairable",
                repair_detail=f"サンドボックス実行時エラー: {payload.get('traceback', '')[-2000:]}",
            )

        ev = payload["evaluation"]
        # n_symbols_with_signal / n_effective_symbols / avg_trades_per_symbol は
        # サンドボックスコンテナ（runner が使う固定イメージ SANDBOX_IMAGE）がホストより
        # 古いバージョンだと出力しない可能性がある。旧イメージ由来のペイロードで
        # KeyError にしてバッチ全体を落とさないよう、dataclass 既定値と同じ値で
        # .get() フォールバックする（#625）。ただしこのフォールバックは
        # 「n_effective_symbols=0 でゲート不合格」という、ルール自体が悪いのか
        # イメージが古いのか見分けがつかない事故を静かに起こしうるため、
        # フォールバックが発動した事実を必ずログに残す。
        missing_keys = [
            key
            for key in ("n_symbols_with_signal", "n_effective_symbols", "avg_trades_per_symbol")
            if key not in ev
        ]
        if missing_keys:
            logger.warning(
                "[factory] サンドボックス出力に鍵が欠落しています（サンドボックスイメージが"
                "ホストより古い可能性が高い）: missing_keys=%s",
                missing_keys,
            )
        portfolio_keys = ("portfolio_sharpe_ratio", "portfolio_max_drawdown", "portfolio_returns")
        if any(key not in ev for key in portfolio_keys):
            # ゲートはポートフォリオ日次リターンで判定する。欠けていれば検定できず
            # 不合格に倒れるため、イメージの版ずれを疑えるようログに残す
            logger.warning(
                "[factory] サンドボックス出力にポートフォリオ指標が欠落しています"
                "（サンドボックスイメージがホストより古い可能性が高い）。"
                "この候補はゲートで判定不能として不合格になります: missing_keys=%s",
                [key for key in portfolio_keys if key not in ev],
            )
        evaluation = FactoryEvaluation(
            hypothesis=hypothesis,
            sharpe_ratio=ev["sharpe_ratio"],
            sharpe_per_trade=ev["sharpe_per_trade"],
            win_rate=ev["win_rate"],
            num_trades=ev["num_trades"],
            max_drawdown=ev["max_drawdown"],
            total_return=ev["total_return"],
            window_returns=ev["window_returns"],
            n_symbols=ev["n_symbols"],
            n_symbols_with_signal=ev.get("n_symbols_with_signal", 0),
            n_effective_symbols=ev.get("n_effective_symbols", 0),
            avg_trades_per_symbol=ev.get("avg_trades_per_symbol", 0.0),
            portfolio_sharpe_ratio=_nan_if_none(ev.get("portfolio_sharpe_ratio")),
            portfolio_max_drawdown=_nan_if_none(ev.get("portfolio_max_drawdown")),
            portfolio_returns=_returns_from_payload(ev.get("portfolio_returns")),
        )
        return SandboxRunResult(kind="gate_evaluated", evaluation=evaluation)
