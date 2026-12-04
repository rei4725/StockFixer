"""ユニットテスト: discord_bot.handle_signal_command の引数の読みと返しの文"""

import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from src.reporting.discord.discord_bot import handle_signal_command

_MODULE = "src.reporting.discord.discord_bot"


def _make_message() -> MagicMock:
    message = MagicMock()
    message.channel.send = AsyncMock()
    return message


def _make_snapshot(market: str, symbol: str, top_features=None) -> MagicMock:
    snapshot = MagicMock()
    snapshot.prediction.market = market
    snapshot.prediction.symbol = symbol
    snapshot.prediction.current_price = 100.0
    snapshot.prediction.avg_pred_price = 101.0
    snapshot.prediction.diff_ratio = 0.01
    snapshot.prediction.model_count = 3
    snapshot.shap_direction = None
    snapshot.top_features = top_features if top_features is not None else []
    return snapshot


def _sent_texts(message: MagicMock) -> list[str]:
    return [call.args[0] for call in message.channel.send.await_args_list]


@patch(f"{_MODULE}.symbol_label", side_effect=lambda market, symbol: symbol)
class TestHandleSignalCommand(unittest.TestCase):
    def test_no_symbol_returns_usage_without_snapshot(self, _label):
        message = _make_message()
        with patch(f"{_MODULE}.get_signal_snapshot") as snap:
            asyncio.run(handle_signal_command(message, ["/signal"]))

        snap.assert_not_called()
        texts = _sent_texts(message)
        self.assertEqual(len(texts), 1)
        self.assertIn("使い方", texts[0])

    def test_symbol_only_defaults_to_us_and_uppercases(self, _label):
        message = _make_message()
        with patch(f"{_MODULE}.get_signal_snapshot", return_value=None) as snap:
            asyncio.run(handle_signal_command(message, ["/signal", "aapl"]))

        snap.assert_called_once_with("us", "AAPL", explain=False)

    def test_explain_in_third_position_defaults_to_us(self, _label):
        message = _make_message()
        with patch(f"{_MODULE}.get_signal_snapshot", return_value=None) as snap:
            asyncio.run(handle_signal_command(message, ["/signal", "AAPL", "--explain"]))

        snap.assert_called_once_with("us", "AAPL", explain=True)

    def test_market_argument_is_lowercased(self, _label):
        message = _make_message()
        with patch(f"{_MODULE}.get_signal_snapshot", return_value=None) as snap:
            asyncio.run(handle_signal_command(message, ["/signal", "7203", "JP"]))

        snap.assert_called_once_with("jp", "7203", explain=False)

    def test_missing_model_returns_not_found(self, _label):
        message = _make_message()
        with patch(f"{_MODULE}.get_signal_snapshot", return_value=None):
            asyncio.run(handle_signal_command(message, ["/signal", "AAPL"]))

        texts = _sent_texts(message)
        self.assertEqual(len(texts), 2)
        self.assertIn("モデルが見つかりませんでした", texts[-1])
        self.assertIn("AAPL", texts[-1])

    def test_explain_without_top_features_adds_skip_line(self, _label):
        message = _make_message()
        snapshot = _make_snapshot("us", "AAPL", top_features=[])
        with patch(f"{_MODULE}.get_signal_snapshot", return_value=snapshot):
            asyncio.run(handle_signal_command(message, ["/signal", "AAPL", "--explain"]))

        body = _sent_texts(message)[-1]
        self.assertIn("SHAP 計算スキップ", body)

    def test_snapshot_body_contains_symbol(self, _label):
        message = _make_message()
        snapshot = _make_snapshot("us", "AAPL")
        with patch(f"{_MODULE}.get_signal_snapshot", return_value=snapshot):
            asyncio.run(handle_signal_command(message, ["/signal", "AAPL"]))

        body = _sent_texts(message)[-1]
        self.assertTrue(body.startswith("```text\n"))
        self.assertIn("=== US / AAPL ===", body)
        self.assertNotIn("SHAP 計算スキップ", body)


if __name__ == "__main__":
    unittest.main()
