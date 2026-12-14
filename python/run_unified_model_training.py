"""
統合モデル学習スクリプト

全銘柄のデータを使用して1つの統合モデルを学習する
多ホライズン: py run_unified_model_training.py --horizons 1 3 5 10
"""

import argparse
import sys

from src.prediction.unified_model_pipeline import train_unified_models_batch
from src.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_MODEL_TYPE = "XGBoostModel"


def unified_ignored_args_error(
    both: bool,
    model_type: str | None,
    model_name: str | None,
    horizons: list[int],
) -> str | None:
    """学習で使わない引数が来たら断る理由を返す。使わない引数が無ければ None（#3309）

    黙って捨てると、名前を付けた試しの学習が本番の統合モデル（標準の名前）を上書きする。
    """
    if both:
        extra = [
            name
            for name, value in (("--model-type", model_type), ("--model-name", model_name))
            if value is not None
        ]
        if not extra:
            return None
        return (
            f"--no-both を付けないと XGBoost と LightGBM の両方を本番の標準の名前で学習・保存し "
            f"{' と '.join(extra)} を使いません。"
            "1つのモデルだけを学習するなら --no-both を付けてください"
        )
    if model_name is not None and any(h != 1 for h in horizons):
        others = " ".join(str(h) for h in horizons if h != 1)
        return (
            f"--model-name は horizon 1 にだけ当たり、--horizons の {others} は"
            "本番の標準の名前で上書きします。--model-name を使うなら --horizons 1 だけにしてください"
        )
    return None


def main():
    from src.orchestration.port_wiring import wire_ports

    wire_ports()
    parser = argparse.ArgumentParser(description="統合モデルを学習する")
    parser.add_argument(
        "--model-type",
        type=str,
        default=None,
        choices=["XGBoostModel", "LightGBMModel"],
        help=f"--no-both のときに学習するモデルタイプ (default: {DEFAULT_MODEL_TYPE})",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help=(
            "--no-both かつ --horizons 1 だけのときに使う保存名 "
            "(default: UnifiedStock{XGBoost|LightGBM}、horizon>1 は _{N}d 付き)"
        ),
    )
    parser.add_argument(
        "--no-both",
        action="store_true",
        help="XGBoostとLightGBM両方ではなく、指定されたモデルのみ学習する",
    )
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=[1],
        metavar="N",
        help="予測ホライズン（営業日）。複数指定可（例: --horizons 1 3 5 10）",
    )
    args = parser.parse_args()
    error = unified_ignored_args_error(
        both=not args.no_both,
        model_type=args.model_type,
        model_name=args.model_name,
        horizons=args.horizons,
    )
    if error is not None:
        parser.error(error)

    train_unified_models_batch(
        horizons=args.horizons,
        both=not args.no_both,
        model_type=args.model_type or DEFAULT_MODEL_TYPE,
        model_name=args.model_name,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.critical(f"統合モデル学習 異常終了: {e}", exc_info=True)
        sys.exit(1)
