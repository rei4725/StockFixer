"""日次損失の率を、環境変数と settings の値から決める（risk_manager から分けた、#3227）"""

import logging
import math
import os

DAILY_LOSS_RATE_ENV = "MAX_DAILY_LOSS_RATE"
DISABLE_DAILY_LOSS_GUARD_ENV = "DISABLE_DAILY_LOSS_GUARD"


def resolve_daily_loss_rate(
    settings_rate: float, default_rate_value: float, log: logging.Logger
) -> float | None:
    """日次損失の率を返す。ガードを無効にするときは None を返す。

    settings_rate は settings の MAX_DAILY_LOSS_RATE、default_rate_value は
    コードの既定（DEFAULT_MAX_DAILY_LOSS_RATE）。log に判断の行を書く。
    """
    if os.getenv(DISABLE_DAILY_LOSS_GUARD_ENV, "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        log.info(f"[risk] {DISABLE_DAILY_LOSS_GUARD_ENV}=1 のため日次損失ガードを無効化します")
        return None

    # 戻す先は環境から読んだ settings の値ではなくコードの既定（#2274）
    default_rate = f"{default_rate_value:.2%}"
    raw_value = os.getenv(DAILY_LOSS_RATE_ENV)
    if raw_value is None or raw_value.strip() == "":
        # .env にだけ書かれた値は os の環境に無く、settings を通って来る（#2274）
        if not math.isfinite(settings_rate) or settings_rate >= 1:
            log.warning(
                f"[risk] settings の {DAILY_LOSS_RATE_ENV}={settings_rate!r} は"
                f"有限で 1 未満の率でないため既定値 {default_rate} を使用します"
            )
            return default_rate_value
        # 0 以下は os の環境の道と同じく無効にする。上限0円で毎朝止めない（#2962）
        if settings_rate <= 0:
            log.info(
                f"[risk] settings の {DAILY_LOSS_RATE_ENV}<=0 のため日次損失ガードを無効化します"
            )
            return None
        return settings_rate

    try:
        rate = float(raw_value)
    except ValueError:
        log.warning(
            f"[risk] {DAILY_LOSS_RATE_ENV}={raw_value!r} を解釈できないため"
            f"既定値 {default_rate} を使用します"
        )
        return default_rate_value

    # nan・inf は比べた結果がいつも偽で、1 以上は残高以上の上限になり、
    # どちらも止めが記録なしに外れるので既定値に戻す（#2250）
    if not math.isfinite(rate) or rate >= 1:
        log.warning(
            f"[risk] {DAILY_LOSS_RATE_ENV}={raw_value!r} は有限で 1 未満の率でないため"
            f"既定値 {default_rate} を使用します"
        )
        return default_rate_value

    if rate <= 0:
        log.info(f"[risk] {DAILY_LOSS_RATE_ENV}<=0 のため日次損失ガードを無効化します")
        return None
    return rate
