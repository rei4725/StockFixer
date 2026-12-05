"""ユニットテスト: discord_bot の /drift_threshold の手続き

handle_drift_threshold_command が、show で今の閾値を返し、set で範囲の中の値だけを
system_config に書き、数でない値・範囲の外の値・不明なキー・引数の不足では書かないことを守る。
"""

import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from src.reporting.discord.discord_bot import handle_drift_threshold_command

_GET = "src.utils.db.system_config.get_config_value"
_SET = "src.utils.db.system_config.set_config_value"


def _make_message() -> MagicMock:
    message = MagicMock()
    message.channel = MagicMock()
    message.channel.send = AsyncMock()
    return message


def _sent_text(message: MagicMock) -> str:
    return " ".join(str(c) for c in message.channel.send.call_args_list)


class TestHandleDriftThresholdShow(unittest.TestCase):
    @patch(_SET)
    @patch(_GET)
    def test_show_sends_both_thresholds(self, mock_get, mock_set):
        values = {
            "drift.mae_threshold": "0.031",
            "drift.hit_rate_threshold": "0.432",
        }
        mock_get.side_effect = lambda key, default: values[key]
        message = _make_message()

        asyncio.run(handle_drift_threshold_command(message, ["/drift_threshold", "show"]))

        message.channel.send.assert_awaited_once()
        text = _sent_text(message)
        self.assertIn("MAE 閾値      : 0.031", text)
        self.assertIn("Hit Rate 閾値 : 0.432", text)
        mock_set.assert_not_called()


class TestHandleDriftThresholdSet(unittest.TestCase):
    @patch(_SET)
    def test_set_mae_writes_mae_key_once(self, mock_set):
        message = _make_message()

        asyncio.run(
            handle_drift_threshold_command(message, ["/drift_threshold", "set", "mae", "0.03"])
        )

        mock_set.assert_called_once_with("drift.mae_threshold", "0.03")
        self.assertIn("0.03", _sent_text(message))

    @patch(_SET)
    def test_set_hit_rate_writes_hit_rate_key_once(self, mock_set):
        message = _make_message()

        asyncio.run(
            handle_drift_threshold_command(message, ["/drift_threshold", "set", "hit_rate", "0.40"])
        )

        mock_set.assert_called_once_with("drift.hit_rate_threshold", "0.4")
        self.assertIn("0.4", _sent_text(message))


class TestHandleDriftThresholdRejects(unittest.TestCase):
    def _run_and_assert_not_written(self, parts: list[str]) -> str:
        message = _make_message()
        with patch(_SET) as mock_set:
            asyncio.run(handle_drift_threshold_command(message, parts))
        mock_set.assert_not_called()
        message.channel.send.assert_awaited_once()
        return _sent_text(message)

    def test_non_numeric_value_is_not_written(self):
        text = self._run_and_assert_not_written(["/drift_threshold", "set", "mae", "abc"])
        self.assertIn("数値ではありません", text)

    def test_zero_is_not_written(self):
        text = self._run_and_assert_not_written(["/drift_threshold", "set", "mae", "0"])
        self.assertIn("0 より大きく 1 未満", text)

    def test_one_is_not_written(self):
        text = self._run_and_assert_not_written(["/drift_threshold", "set", "mae", "1"])
        self.assertIn("0 より大きく 1 未満", text)

    def test_unknown_key_is_not_written(self):
        text = self._run_and_assert_not_written(["/drift_threshold", "set", "foo", "0.1"])
        self.assertIn("不明なキー", text)

    def test_no_arguments_sends_usage(self):
        text = self._run_and_assert_not_written(["/drift_threshold"])
        self.assertIn("/drift", text)

    def test_set_without_value_sends_usage(self):
        text = self._run_and_assert_not_written(["/drift_threshold", "set", "mae"])
        self.assertIn("/drift", text)


if __name__ == "__main__":
    unittest.main()
