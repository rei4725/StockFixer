"""_write_params_atomically が書くバイトが変わらないこと（Issue 2385）。

本文を utils.atomic_json.write_json_atomic に寄せても、書く JSON の形
（ensure_ascii=False・indent=2・末尾の改行なし・UTF-8・OS の改行）は前と同じであることを、
固定の期待値と比べて確かめる。
"""

import os
import tempfile
import unittest

from src.backtest.optimizer import persistence

_ALL_PARAMS = {
    "jp_7203": {
        "market": "jp",
        "symbol": "7203",
        "sort_by": "sharpe_ratio",
        "threshold": 0.02,
        "stop_loss_pct": None,
        "position_sizing": "full",
        "metrics": {"sharpe_ratio": 1.5, "num_trades": 50, "pbo": None},
    },
    "us_AAPL": {"note": "日本語", "threshold": 0.01},
}

_EXPECTED = (
    (
        "{\n"
        '  "jp_7203": {\n'
        '    "market": "jp",\n'
        '    "symbol": "7203",\n'
        '    "sort_by": "sharpe_ratio",\n'
        '    "threshold": 0.02,\n'
        '    "stop_loss_pct": null,\n'
        '    "position_sizing": "full",\n'
        '    "metrics": {\n'
        '      "sharpe_ratio": 1.5,\n'
        '      "num_trades": 50,\n'
        '      "pbo": null\n'
        "    }\n"
        "  },\n"
        '  "us_AAPL": {\n'
        '    "note": "日本語",\n'
        '    "threshold": 0.01\n'
        "  }\n"
        "}"
    )
    .replace("\n", os.linesep)
    .encode("utf-8")
)
# 前の手順も今の手順もテキストの形で開くため、改行は OS のもの（Windows では CRLF）になる


class TestWriteParamsBytes(unittest.TestCase):
    def test_written_bytes_match_fixed_expectation(self):
        with tempfile.TemporaryDirectory() as root:
            json_path = os.path.join(root, "optimal_params.json")
            with open(json_path, "w", encoding="utf-8") as f:
                f.write("{}")

            persistence._write_params_atomically(json_path, _ALL_PARAMS)

            with open(json_path, "rb") as f:
                self.assertEqual(f.read(), _EXPECTED)
            # 一時ファイルを残さない
            self.assertEqual(os.listdir(root), ["optimal_params.json"])


if __name__ == "__main__":
    unittest.main()
