"""
予測パイプラインサービス

銘柄別モデル・統合モデルでの全銘柄予測、Top10/Worst10集計、DB保存を行う
"""

import glob
import json
import logging
import os
import warnings
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime

import pandas as pd

from config.data import MAX_PREDICTION_WORKERS
from src.domain.split_steps import pending_split_steps
from src.prediction.base_bar_date import (
    _actual_ratio_and_match,
    _base_bar_date,
    _split_adjust_scale,
)
from src.prediction.db import save_prediction_results
from src.prediction.predict_single import predict_single_stock
from src.prediction.prediction_run_stats import collect_prediction_run_stats
from src.prediction.types import INDIVIDUAL_MODEL_VERSION, PredictionResult
from src.prediction.unified_run_summary import log_unified_prediction_summary
from src.utils.data_path_utils import get_models_dir
from src.utils.db import get_active_symbols
from src.utils.df_to_string import df_to_pretty_string
from src.utils.logger import get_logger
from src.utils.optimal_params_loader import hold_read_lock, optimal_params_read_path
from src.utils.run_context import new_run_context

# yfinanceの警告を抑制
warnings.filterwarnings("ignore", category=FutureWarning)
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

logger = get_logger(__name__)

MAX_WORKERS = MAX_PREDICTION_WORKERS
# 精度チェックで「まだデータなし」の行をログに出す件数の上限
_NO_FUTURE_SAMPLE_LIMIT = 5


def get_optimal_params(market: str, symbol: str) -> dict:
    """
    保存された最適パラメータをJSONから読み込む。

    Args:
        market: マーケット識別子
        symbol: 銘柄シンボル

    Returns:
        最適パラメータ辞書、見つからない場合は空辞書
    """
    # 発注の読む側と同じ置き場（週の最適化の結果があればそれ、無ければ初めの値）（#1081）
    json_path = optimal_params_read_path()

    try:
        # 週の最適化の置き換えの一瞬を読まないよう、書き手と同じロックの内で開く（#2007）
        with hold_read_lock(json_path):
            if not json_path.exists():
                return {}
            with open(json_path, "r", encoding="utf-8") as f:
                all_params = json.load(f)
        key = f"{market}_{symbol}"
        params = all_params.get(key, {})
        if params:
            logger.debug(
                f"[{market}_{symbol}] 最適パラメータを読み込みました: "
                f"閉値={params.get('threshold')}, "
                f"SharpeRatio={params.get('metrics', {}).get('sharpe_ratio')}"
            )
        return params
    except Exception as e:
        logger.error(f"[{market}_{symbol}] 最適パラメータ読み込みエラー: {e}", exc_info=True)
        return {}


def find_model_files(model_root=None, model_name="StockXGBoostModel.joblib"):
    """モデルディレクトリを再帰的に探索し、(market, symbol, model_path)のリストを返す。"""
    if model_root is None:
        model_root = get_models_dir()
    pattern = os.path.join(model_root, "*_*", model_name)
    files = glob.glob(pattern)
    result = []
    for path in files:
        parts = path.replace("\\", "/").split("/")
        if len(parts) >= 3:
            market_symbol = parts[-2]
            if "_" in market_symbol:
                market, symbol = market_symbol.split("_", 1)
                result.append((market, symbol, path))
    return result


def predict_all_individual(max_workers=MAX_WORKERS):
    """
    銘柄別モデルで全銘柄の予測を実行する

    Returns:
        list[PredictionResult]: 各銘柄の予測結果
    """
    model_types = ["StockXGBoostModel.joblib", "StockLightGBMModel.joblib"]
    all_keys = set()
    for model_type in model_types:
        model_files = find_model_files(model_name=model_type)
        for market, symbol, _ in model_files:
            all_keys.add((market, symbol))

    tasks = [(market, symbol, model_types) for market, symbol in all_keys]
    output_rows: list[PredictionResult] = []
    logger.info(f"並列予測開始（銘柄別モデル）: {len(tasks)}銘柄, ワーカー数: {max_workers}")

    def wrapper(args):
        market, symbol, mtypes = args
        try:
            return predict_single_stock(market, symbol, model_types=mtypes)
        except Exception as e:
            logger.error(f"[{market}_{symbol}] 予測エラー: {e}", exc_info=True)
            return None

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(wrapper, task): task for task in tasks}
        for future in as_completed(futures):
            result = future.result()
            if result is not None:
                output_rows.append(result)

    return output_rows


def predict_all_unified(
    max_workers=MAX_WORKERS, on_error: Callable[[str, str], None] | None = None
):
    """
    統合モデルで全銘柄の予測を実行する

    Args:
        on_error: 例外で予想を出せなかった銘柄ごとに (market, symbol) で呼ぶ（#1118）

    Returns:
        list[PredictionResult]: 各銘柄の予測結果
    """
    from src.prediction.predict_unified import (
        collect_base_price_skips,
        predict_with_unified_model,
        preload_models,
    )
    from src.prediction.types import UNIFIED_PREDICTION_MODEL_NAMES

    # daily.py の requested_models と同じ定数を参照する（I-4 対策）。
    model_types = list(UNIFIED_PREDICTION_MODEL_NAMES)

    # モデルを事前ロード（並列実行前に1回だけロード）
    preload_models(model_types)

    all_keys = get_active_symbols()
    # 特徴量が古いため予想を出さなかった銘柄（list.append はスレッドをまたいでも安全）
    stale_keys: list[tuple[str, str]] = []

    def on_stale(market: str, symbol: str) -> None:
        stale_keys.append((market, symbol))

    def wrapper(args):
        market, symbol = args
        try:
            return predict_with_unified_model(
                market, symbol, model_types=model_types, on_stale=on_stale
            )
        except Exception as e:
            logger.error(f"[{market}_{symbol}] 予測エラー: {e}", exc_info=True)
            error_keys.append((market, symbol))
            return None

    error_keys: list[tuple[str, str]] = []
    output_rows: list[PredictionResult] = []
    logger.info(f"並列予測開始（統合モデル）: {len(all_keys)}銘柄, ワーカー数: {max_workers}")

    # クリップと0埋めの数を回の終わりにログに出す（#1318）。基準の値段の飛ばしは門の文に使う（#1662）
    with collect_prediction_run_stats("unified"), collect_base_price_skips():
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(wrapper, task): task for task in all_keys}
            for future in as_completed(futures):
                result = future.result()
                if result is not None:
                    output_rows.append(result)

    log_unified_prediction_summary(
        len(output_rows),
        len(all_keys),
        stale_keys,
        error_keys,
        all_keys=[(m, s) for m, s in all_keys],
        predicted_keys=[(r.market, r.symbol) for r in output_rows],
    )
    if on_error is not None:
        for market, symbol in error_keys:
            on_error(market, symbol)
    return output_rows


def output_top_worst_results(
    output_rows: list[PredictionResult],
    mode="individual",
    shadow_mode: bool = False,
    model_version: str = "production",
):
    """
    予測結果からTop10/Worst10を出力し、全結果をDBに保存する

    シャドーモード時は model_version を各 PredictionResult に付与して保存する。
    production / challenger 両バージョンを同一テーブルに共存させることで、
    一定期間後の定量評価（Sharpe / Hit Rate）に使用する。

    Args:
        output_rows: predict_all_*の戻り値（list[PredictionResult]）
        mode: "individual" or "unified"
        shadow_mode: True のとき model_version を付与する
        model_version: モデルバージョンラベル（デフォルト "production"）
    """
    if not output_rows:
        logger.warning("有効な結果がありませんでした。")
        return

    run_ctx = new_run_context()
    now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger.info(f"予測パイプライン開始: run_id={run_ctx.run_id}")

    if shadow_mode:
        # model_version を付与（未設定の行のみ上書きする）
        tagged_rows = []
        for r in output_rows:
            if r.model_version is None:
                tagged_rows.append(replace(r, model_version=model_version))
            else:
                tagged_rows.append(r)
        save_rows = tagged_rows
        logger.info(f"シャドーモード予測実行: model_version={model_version}, {len(save_rows)}銘柄")
    else:
        save_rows = output_rows

    # 全予測結果をDBに保存（Delete-Insert）
    save_prediction_results(now_str, save_rows)

    # 表示用 DataFrame変換（ログ出力用）
    df_result = PredictionResult.to_dataframe(output_rows)
    display_columns = [
        "market",
        "symbol",
        "current_price",
        "avg_pred_price",
        "diff_ratio",
        "model_count",
    ]

    for market, df_market in df_result.groupby("market"):
        df_top10 = df_market.sort_values("diff_ratio", ascending=False).head(10)
        logger.info(
            df_to_pretty_string(
                df_top10[display_columns],
                header=f"=== {market} 差異割合上位10銘柄 ({mode}) === 実行日時: {now_str}",
            )
        )
        df_worst10 = df_market.sort_values("diff_ratio", ascending=True).head(10)
        logger.info(
            df_to_pretty_string(
                df_worst10[display_columns],
                header=f"=== {market} 差異割合ワースト10銘柄 ({mode}) === 実行日時: {now_str}",
            )
        )

    logger.info(f"結果保存完了: predicted_at={now_str}")


def run_predict_single(market: str, symbol: str):
    """
    単一銘柄の予測結果を表示・DB保存する

    銘柄別のモデルの予想なので INDIVIDUAL_MODEL_VERSION で保存し、production の採点に
    混ぜない（#1457）。

    Args:
        market: マーケット識別子
        symbol: 銘柄シンボル
    """
    import pprint

    result = predict_single_stock(market, symbol)
    if result is None:
        logger.warning("予測に失敗しました。モデルまたはデータが存在しない可能性があります。")
    else:
        pprint.pprint(vars(result), sort_dicts=False, width=120)
        now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_prediction_results(now_str, [replace(result, model_version=INDIVIDUAL_MODEL_VERSION)])


def run_predict_watchlist():
    """監視リストの全銘柄を予測・DB保存する（INDIVIDUAL_MODEL_VERSION で保存。#1457）。"""
    import csv

    from src.utils.data_path_utils import get_monitor_list_path

    watchlist_path = get_monitor_list_path()
    output_rows = []
    with open(watchlist_path, encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 2:
                continue
            market, symbol = row[0], row[1]
            company = row[2] if len(row) > 2 else ""
            result = predict_single_stock(market, symbol)
            if result is None:
                logger.warning(f"{market},{symbol} ({company}) の予測に失敗しました。")
            else:
                print(f"{market},{symbol} ({company}) の予想株価:")
                import pprint

                pprint.pprint(vars(result), sort_dicts=False, width=120)
                print("-" * 40)
                output_rows.append(replace(result, model_version=INDIVIDUAL_MODEL_VERSION))

    if output_rows:
        now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_prediction_results(now_str, output_rows)
        print(f"\n結果保存完了: run_timestamp={now_str}")


def run_accuracy_check(
    horizon: int = 1,
    model_name: str = "unified",
    model_version_filter: str = None,
    skip_predicted_at: Callable[[str], bool] | None = None,
) -> pd.DataFrame:
    """
    過去の予測結果と実際の株価を照合し、精度を prediction_accuracy テーブルに保存する。

    予測日当日の OHLCV が取得できた銘柄のみ採点する。予測した翌営業日（horizon 日後）の
    終値が DB に存在するかを確認し、存在すれば記録する。

    Args:
        horizon: チェック対象のホライズン（デフォルト 1 = 翌日予測を評価）
        model_name: prediction_accuracy テーブルに記録するモデル名ラベル
        model_version_filter: prediction_results の model_version でフィルタ（None なら全件）
        skip_predicted_at: predicted_at を受けて True を返す行は採点しない（None なら外さない）。
            日次の道のやり直しで今日の回の行だけを外すのに使う（#1255）

    Returns:
        pd.DataFrame: 今回採点した行のサマリー
    """
    from src.prediction.db import (
        load_drift_summary,
        load_prediction_results,
        save_prediction_accuracy,
    )
    from src.utils.db import load_raw_ohlcv

    logger.info(
        f"=== 予測精度チェック開始 (horizon={horizon}, model_name={model_name}, "
        f"model_version_filter={model_version_filter}) ==="
    )

    # 直近の予測結果を取得（model_version フィルタ付き）。読み込みの失敗は行が無いことと分け、
    # 例外として日次の道の [2/6] の知らせに乗せる（#1282）
    df_pred = load_prediction_results(
        limit=5000, model_version=model_version_filter, raise_on_error=True
    )
    if df_pred is None or df_pred.empty:
        logger.info("予測結果が存在しません（model_version=%s）。", model_version_filter)
        return pd.DataFrame()

    new_rows: list[dict] = []
    # 採点を飛ばした件数を continue の分かれ道ごとに数え、完了ログに出す（0件の原因の切り分け用）
    skipped = {
        "必須の値なし": 0,
        "外した回": 0,
        "predicted_at形式不正": 0,
        "予想値段なし": 0,
        "足なし": 0,
        "まだデータなし": 0,
        "分割の比が合わない": 0,
        "記録待ちの分割の段差": 0,
        "足の読み込み失敗": 0,
    }
    # 足を読めなかった銘柄。足なしと分け、採点できた行を保存した後に例外にする（#2392）
    ohlcv_read_failed: list[str] = []
    # まだデータなしで飛ばした行の値を数件だけ残し、日付の比べが合わない原因の切り分けに使う
    no_future_samples: list[str] = []
    # まだデータなしの行を上限なしで集め、採点の記録に残す（#2786）
    no_future_rows: list[dict[str, str]] = []

    for _, pred in df_pred.iterrows():
        market = pred.get("market")
        symbol = pred.get("symbol")
        predicted_at_str = pred.get("predicted_at", "")
        predicted_price = pred.get("avg_pred_price")
        current_price = pred.get("current_price")

        # 文字列の列でも NULL は NaN になり、NaN は真と判定されるため pd.isna でも確かめる
        if any(pd.isna(v) or not v for v in (market, symbol, predicted_at_str)):
            skipped["必須の値なし"] += 1
            continue

        if skip_predicted_at is not None and skip_predicted_at(str(predicted_at_str)):
            skipped["外した回"] += 1
            continue

        # predicted_at は YYYYMMDD_HHMMSS 形式（UTC）。基準の日は予想の時刻に引けていた最後の足の日
        try:
            pred_date = _base_bar_date(predicted_at_str, market)
        except ValueError:
            skipped["predicted_at形式不正"] += 1
            continue

        # DB の NULL は DataFrame では NaN になるため、None と同じく欠けとして扱う
        if pd.isna(predicted_price) or pd.isna(current_price):
            skipped["予想値段なし"] += 1
            continue

        # 翌 horizon 営業日後の実績終値を取得
        # 読み込みの失敗は足が無いことと分けて数え、ループの後で例外にする（#2392）
        try:
            ohlcv = load_raw_ohlcv(market, symbol, raise_on_error=True)
        except Exception:
            skipped["足の読み込み失敗"] += 1
            ohlcv_read_failed.append(f"{market}/{symbol}")
            continue
        if ohlcv is not None and not ohlcv.empty:
            # 終値の欠けた足（NULL・無限）を落とし、次の終値のある足で採点する
            close = pd.to_numeric(ohlcv["Close"], errors="coerce")
            ohlcv = ohlcv[close.notna() & ~close.isin([float("inf"), float("-inf")])]
        if ohlcv is None or ohlcv.empty:
            skipped["足なし"] += 1
            continue

        ohlcv = ohlcv.sort_index()
        future_dates = ohlcv.index[ohlcv.index > pred_date]
        if len(future_dates) < horizon:
            skipped["まだデータなし"] += 1
            no_future_rows.append(
                {
                    "market": str(market),
                    "symbol": str(symbol),
                    "predicted_at": str(predicted_at_str),
                    "last_bar_date": str(pd.Timestamp(ohlcv.index[-1]).date()),
                }
            )
            if len(no_future_samples) < _NO_FUTURE_SAMPLE_LIMIT:
                no_future_samples.append(
                    f"{market}/{symbol} predicted_at={predicted_at_str} "
                    f"pred_date={pred_date.date()} 足の最後={ohlcv.index[-1]} "
                    f"足の日付の型={ohlcv.index.dtype}"
                )
            continue

        # raw の足は分割で調整し直されることがあるため、予想の日以前の最後の足の終値と
        # 保存した現在値の比から分割を見つけ、現在値と予想の値段を足と同じ水準に直す。
        # 予想の日以前の足が無いときは確かめられないので、保存した値のまま比べる
        base_dates = ohlcv.index[ohlcv.index <= pred_date]
        if len(base_dates) > 0:
            base_close = float(ohlcv.loc[base_dates[-1], "Close"])
            scale = _split_adjust_scale(float(current_price), base_close)
            if scale is None:
                skipped["分割の比が合わない"] += 1
                continue
            if scale != 1.0:
                current_price = current_price * scale
                predicted_price = predicted_price * scale

        actual_day = future_dates[horizon - 1]
        # 基準の足から実績の足までに記録待ちの分割の段差があれば、実績を空にして保存し直し、
        # 前の回に保存した偽の外れを集計から外す（集計は direction_match が NULL の行を数えない）。
        # 記録が届き raw の足が調整し直されると、段差が消えて上の分割の直しで採点し直される（#2035）
        if len(base_dates) > 0 and pending_split_steps(
            ohlcv.loc[base_dates[-1] : actual_day], ohlcv.index[-1]
        ):
            skipped["記録待ちの分割の段差"] += 1
            new_rows.append(
                {
                    "market": market,
                    "symbol": symbol,
                    "model_name": model_name,
                    "predicted_at": predicted_at_str,
                    "horizon": horizon,
                    "predicted_price": predicted_price,
                    "actual_price": None,
                    "predicted_ratio": (
                        (predicted_price - current_price) / current_price if current_price else None
                    ),
                    "actual_ratio": None,
                    "direction_match": None,
                }
            )
            continue

        actual_price = float(ohlcv.loc[actual_day, "Close"])
        predicted_ratio = (
            (predicted_price - current_price) / current_price if current_price else None
        )
        actual_ratio, direction_match = _actual_ratio_and_match(
            current_price, predicted_ratio, actual_price
        )

        new_rows.append(
            {
                "market": market,
                "symbol": symbol,
                "model_name": model_name,
                "predicted_at": predicted_at_str,
                "horizon": horizon,
                "predicted_price": predicted_price,
                "actual_price": actual_price,
                "predicted_ratio": predicted_ratio,
                "actual_ratio": actual_ratio,
                "direction_match": direction_match,
            }
        )

    if no_future_samples:
        logger.info("まだデータなしの例: %s", " | ".join(no_future_samples))

    # 書き込みに落ちた行があれば例外が上がり、日次の [2/6] の失敗の知らせに届く（#1371）
    saved = save_prediction_accuracy(new_rows) if new_rows else 0

    # サマリーを返す
    skipped_str = ", ".join(f"{reason}={count}" for reason, count in skipped.items())
    logger.info(
        f"精度チェック完了: {len(new_rows)}件 採点, {saved}件 保存 "
        f"(読み込み={len(df_pred)}件, 飛ばした理由: {skipped_str})"
    )
    from src.prediction.accuracy_skip_record import write_accuracy_skip_record  # #2648

    write_accuracy_skip_record(
        model_name,
        horizon,
        len(df_pred),
        len(new_rows),
        saved,
        skipped,
        no_future_rows=no_future_rows,
    )

    # 足を読めなかった銘柄があれば、保存の後に例外にして日次の [2/6] の知らせに乗せる（#2392）
    if ohlcv_read_failed:
        raise RuntimeError(
            f"market_data_raw を読めず採点できなかった予想が {len(ohlcv_read_failed)} 件ある: "
            + ", ".join(ohlcv_read_failed[:_NO_FUTURE_SAMPLE_LIMIT])
        )

    # 採点の行は版にかかわらず model_name="production" なので、production の版の境より後の
    # 予想だけで数える。境が分からなければ絞らず、challenger には境を当てない（#2556）
    since: datetime | None = None
    if model_name == "production":
        from src.prediction.challenger_window import current_production_changed_at

        since = current_production_changed_at()
    # 集計の読み込みの失敗も空の表にせず例外にする（#2392）
    return load_drift_summary(
        horizon=horizon, model_name=model_name, raise_on_error=True, since=since
    )
