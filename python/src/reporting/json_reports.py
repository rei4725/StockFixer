"""results の下の1件1ファイルの JSON を、ファイル名の順に読む共通の部品（#2440）。

paper_weekly_trend と volatility_compare_trend に同じ本文で写していた読み込みを1か所にする。

- ファイル名の順に読む
- 読めないファイル（OSError・ValueError）と dict でないものは、呼び手の logger で警告を出して飛ばす
- ファイル名の拡張子を除いた名前を name_key に入れる（既にあれば上書きしない）

JSON の値を数として読む finite_number もここに置く（#2653）。
欠けを NaN にして数として読む number_or_nan もここに置く（#2769）。
NaN を残し欠けを None にして数として読む float_or_none もここに置く（#2779）。
JSON の値を整数として読む int_or_none もここに置く（#2694）。
float を切り捨てず int だけを受ける exact_int_or_none もここに置く（#2840）。
JSON の値を文字列・真偽として読む text_or_none・bool_or_none もここに置く（#2709）。
欠けを pd.NA にして読む number_or_na・bool_or_na・text_or_na もここに置く（#2860）。
日付の名前の記録を読む DATED_JSON_NAME_PATTERN と read_dated_json_files もここに置く（#3698）。
置き場を listdir で読み名前の正規表現に合う JSON を読む read_listed_json_files もここに置く（#2943）。
名前の形に合う JSON を読み name_key を上書きする read_named_rule_reports もここに置く（#2880）。
記録の並びの直近 N 日だけを元の順のまま残す tail_days_records もここに置く（#3443）。
"""

import glob
import json
import logging
import math
import os
import re
from collections.abc import Callable
from typing import Any

import pandas as pd


def finite_number(value: Any) -> float | None:
    """数（int・float）なら float にして返す。bool・数でないもの・NaN は None にする（#2653）。

    inf はそのまま返す（置き換えの前の各流れの表の _number と同じ）。
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return None if math.isnan(number) else number


def number_or_nan(value: Any) -> float:
    """数（int・float）なら float にして返す。bool・数でないものは NaN にする（#2769）。

    NaN・inf はそのまま返す（置き換えの前の accuracy_breakdown_trend と top_misses_trend の
    _number と同じ）。
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return math.nan
    return float(value)


def float_or_none(value: Any) -> float | None:
    """数（int・float）なら float にして返す。bool・数でないものは None にする（#2779）。

    NaN・inf はそのまま返す（置き換えの前の db_maintenance_trend と drift_check_symbol_trend の
    _number と同じ）。
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def int_or_none(value: Any) -> int | None:
    """数（int・float）なら int にして返す（float は切り捨て）。bool・数でないものは None（#2694）。

    NaN・inf の float は int() が投げるまま（置き換えの前の各流れの表の _integer と同じ）。
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value)


def exact_int_or_none(value: Any) -> int | None:
    """int ならそのまま返す。bool・数でないものは None（#2840）。

    float は None。int_or_none と違い切り捨てない（置き換えの前の accuracy_skip_trend と
    horizon_exit_trend の _count と同じ）。
    """
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def text_or_none(value: Any) -> str | None:
    """文字列ならそのまま返す（空の文字列も）。文字列でないものは None（#2709）。"""
    return value if isinstance(value, str) else None


def bool_or_none(value: Any) -> bool | None:
    """真偽ならそのまま返す。真偽でないもの（1・0・"true" など）は None（#2709）。"""
    return value if isinstance(value, bool) else None


def number_or_na(value: Any) -> Any:
    """数（int・float）なら値のまま返す（int は int のまま）。bool・数でないものは pd.NA（#2860）。

    NaN・inf はそのまま返す（置き換えの前の promotion_gate_trend と backtest_promotion_trend の
    _number と同じ）。
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return pd.NA
    return value


def bool_or_na(value: Any) -> Any:
    """真偽ならそのまま返す。真偽でないもの（1・0・"true" など）は pd.NA（#2860）。"""
    return value if isinstance(value, bool) else pd.NA


def text_or_na(value: Any) -> Any:
    """文字列ならそのまま返す（空の文字列も）。文字列でないものは pd.NA（#2860）。"""
    return value if isinstance(value, str) else pd.NA


def read_json_reports(
    directory: str,
    pattern: str,
    name_key: str,
    label: str,
    logger: logging.Logger,
) -> list[dict]:
    """directory の pattern に合う JSON をファイル名の順に読む（読めないものは飛ばす）。"""
    reports: list[dict] = []
    for path in sorted(glob.glob(os.path.join(directory, pattern))):
        try:
            with open(path, encoding="utf-8") as f:
                report = json.load(f)
        except (OSError, ValueError) as e:
            logger.warning("%s を読めず飛ばす: %s (%s)", label, path, e)
            continue
        if not isinstance(report, dict):
            logger.warning("%s の形が違うため飛ばす: %s", label, path)
            continue
        report.setdefault(name_key, os.path.splitext(os.path.basename(path))[0])
        reports.append(report)
    return reports


def read_named_json_files(
    directory: str,
    name_pattern: re.Pattern[str],
    label: str,
    logger: logging.Logger,
) -> list[tuple[str, dict]]:
    """directory の *.json を名前の順に読み、(名前の1つ目の組, 中身) を返す（#2572）。

    drift_check_trend と prediction_coverage_trend に写していた本文を1か所にする。
    名前が name_pattern に合わないもの、読めないもの、dict でないものは、
    呼び手の logger で「<label>の…」の警告を出して飛ばす（label の後に空白を入れない）。
    """
    records: list[tuple[str, dict]] = []
    for path in sorted(glob.glob(os.path.join(directory, "*.json"))):
        match = name_pattern.match(os.path.basename(path))
        if match is None:
            logger.warning("%sの名前の形が違うため飛ばす: %s", label, path)
            continue
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
            logger.warning("%sを読めず飛ばす: %s (%s)", label, path, e)
            continue
        if not isinstance(data, dict):
            logger.warning("%sの形が違うため飛ばす: %s", label, path)
            continue
        records.append((match.group(1), data))
    return records


# 日付の名前（YYYY-MM-DD.json）の記録の名前の形。1つ目の組が日付（#3698）
DATED_JSON_NAME_PATTERN = re.compile(r"^(\d{4}-\d{2}-\d{2})\.json$")


def read_dated_json_files(
    directory: str,
    label: str,
    logger: logging.Logger,
) -> list[tuple[str, dict]]:
    """directory の YYYY-MM-DD.json を日の順に読み、(日付, 中身) を返す（#3698）。

    read_named_json_files を DATED_JSON_NAME_PATTERN で呼ぶだけ。警告は呼び手の logger に、
    「<label>の…」の文で出す。
    """
    return read_named_json_files(directory, DATED_JSON_NAME_PATTERN, label, logger)


def read_listed_json_files(
    directory: str,
    name_pattern: re.Pattern[str],
    label: str,
    logger: logging.Logger,
    sort_key: Callable[[str], Any] | None = None,
) -> list[tuple[str, dict]]:
    """directory を listdir で読み、名前が name_pattern に合う JSON の (ファイル名, 中身) を返す（#2943）。

    promotion_gate_trend と backtest_promotion_trend に写していた本文を1か所にする。
    - 置き場を読めなければ「<label>の置き場を読めない」の警告1回で空を返す
    - 名前の合わないものは警告なしで飛ばす
    - 名前の順（sort_key があればそれ）に並べる
    - 読めないもの・dict でないものは、呼び手の logger で警告を出して飛ばす（label の後に空白を入れない）
    """
    try:
        names = os.listdir(directory)
    except OSError as e:
        logger.warning("%sの置き場を読めない: %s (%s)", label, directory, e)
        return []
    records: list[tuple[str, dict]] = []
    for name in sorted((n for n in names if name_pattern.match(n)), key=sort_key):
        path = os.path.join(directory, name)
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError) as e:
            logger.warning("%sの JSON を読めず飛ばす: %s (%s)", label, path, e)
            continue
        if not isinstance(data, dict):
            logger.warning("%sの JSON の形が違うため飛ばす: %s", label, path)
            continue
        records.append((name, data))
    return records


def read_named_rule_reports(
    report_dir: str,
    name_pattern: re.Pattern[str],
    label: str,
    name_key: str,
    log: logging.Logger,
) -> list[dict]:
    """report_dir の直下の名前の形に合う *.json を名前の順に読む（#2880）。

    形に合わない名前は警告を出さずに飛ばす。読めないもの・dict でないものは log に
    label を頭にした警告を出して飛ばす。拡張子を除いた名前を name_key に入れる（既にあっても上書きする）。
    """
    reports: list[dict] = []
    for path in sorted(glob.glob(os.path.join(report_dir, "*.json"))):
        name = os.path.basename(path)
        if not name_pattern.match(name):
            continue
        try:
            with open(path, encoding="utf-8") as f:
                report = json.load(f)
        except (OSError, ValueError) as e:
            log.warning("%s を読めず飛ばす: %s (%s)", label, path, e)
            continue
        if not isinstance(report, dict):
            log.warning("%s の形が違うため飛ばす: %s", label, path)
            continue
        report[name_key] = os.path.splitext(name)[0]
        reports.append(report)
    return reports


def tail_days_records(
    records: list[tuple[str, dict]],
    date_of: Callable[[tuple[str, dict]], str],
    tail: int,
) -> list[tuple[str, dict]]:
    """直近 tail 日の記録だけを元の順のまま残す（同じ日の回はすべて残す。#3443）。

    日は date_of で記録から取る。tail が 0 以下なら空を返す。
    horizon_exit_symbol_days と settle_order_days に写していた _tail_days を1か所にする。
    """
    if tail <= 0:
        return []
    kept_dates = set(sorted({date_of(r) for r in records})[-tail:])
    return [r for r in records if date_of(r) in kept_dates]
