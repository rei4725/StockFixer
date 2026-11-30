"""送りの答えが断りかの判定（#2279）。

recording・sl_tp・rejected の3つが読むため、循環しない置き場に置く（#2333）。
"""

from typing import Any


def _is_rejected(result: Any) -> bool:
    """送りの答えが断りか。dict でない答えは今までどおり受けられたものとして扱う（#2279）"""
    if not isinstance(result, dict):
        return False
    return result.get("status") == "rejected" or not result.get("order_id")
