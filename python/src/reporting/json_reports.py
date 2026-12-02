"""results の下の1件1ファイルの JSON を、ファイル名の順に読む共通の部品（#2440）。

paper_weekly_trend と volatility_compare_trend に同じ本文で写していた読み込みを1か所にする。

- ファイル名の順に読む
- 読めないファイル（OSError・ValueError）と dict でないものは、呼び手の logger で警告を出して飛ばす
- ファイル名の拡張子を除いた名前を name_key に入れる（既にあれば上書きしない）
"""

import glob
import json
import logging
import os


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
