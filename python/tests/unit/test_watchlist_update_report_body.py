"""Unit tests: 週のウォッチリスト更新の知らせの本文（#2573）

send_watchlist_update_report が組み立てる追加・削除・保留・安全弁・合計の行と、
removed_unverified だけの差分でも送る枝を、本文の文字列で確かめる。
symbol_name_suffix は DB を読まないよう空文字を返すものに差し替える。
"""

import unittest
from unittest.mock import patch

_SEND = "src.reporting.discord.discord_utils.send_webhook_text_chunked"
_SUFFIX = "src.reporting.discord.discord_utils.symbol_name_suffix"


def _body(mock_send) -> list[str]:
    mock_send.assert_called_once()
    return mock_send.call_args.args[0].split("\n")


class TestWatchlistUpdateReportBody(unittest.TestCase):
    """ウォッチリスト更新の知らせの本文の行"""

    @patch(_SUFFIX, return_value="")
    @patch(_SEND, return_value=True)
    def test_added_removed_and_total_lines(self, mock_send, _mock_suffix):
        """追加・削除の行が件数とコードつきで出て、合計が kept + added になること"""
        from src.reporting.discord.discord_utils import send_watchlist_update_report
        from src.watchlist.manager import WatchlistDiff

        diff = WatchlistDiff(
            market="jp",
            added=["7203", "6758"],
            removed=["9984"],
            kept=["8306", "9432", "4063"],
        )
        result = send_watchlist_update_report([diff])

        self.assertTrue(result)
        lines = _body(mock_send)
        self.assertIn("🔄 **ウォッチリスト更新** — ", lines[0])
        self.assertEqual(lines[1], "━" * 28)
        self.assertEqual(lines[2], "")  # 市場の見出しは "\n" で始まる
        self.assertIn("**JP**", lines[3])
        self.assertIn("➕ 追加 (2銘柄): `7203`, `6758`", lines)
        self.assertIn("➖ 削除 (1銘柄): `9984`", lines)
        self.assertIn("📋 合計: 5銘柄", lines)
        self.assertFalse(any("保留" in line for line in lines))
        self.assertFalse(any("安全弁" in line for line in lines))

    @patch(_SUFFIX, return_value="")
    @patch(_SEND, return_value=True)
    def test_removed_unverified_only_is_sent(self, mock_send, _mock_suffix):
        """added・removed が空で removed_unverified だけでも送られ、保留の行が出ること"""
        from src.reporting.discord.discord_utils import send_watchlist_update_report
        from src.watchlist.manager import WatchlistDiff

        diff = WatchlistDiff(
            market="jp",
            removed_unverified=["285A", "130A"],
            kept=["7203", "285A", "130A"],
        )
        self.assertFalse(diff.has_changes)

        send_watchlist_update_report([diff])

        lines = _body(mock_send)
        self.assertIn("⚠️ 指数除外・取引可能のため保留 (2銘柄): `285A`, `130A`", lines)
        self.assertIn("📋 合計: 3銘柄", lines)
        self.assertFalse(any(line.startswith("➕ 追加") for line in lines))
        self.assertFalse(any(line.startswith("➖ 削除") for line in lines))

    @patch(_SUFFIX, return_value="")
    @patch(_SEND, return_value=True)
    def test_capped_and_unchanged_market_still_listed(self, mock_send, _mock_suffix):
        """capped で安全弁の行が出て、変更の無い市場も見出しと合計の行が出ること"""
        from src.reporting.discord.discord_utils import send_watchlist_update_report
        from src.watchlist.manager import WatchlistDiff

        jp = WatchlistDiff(market="jp", removed=["9984"], kept=["7203"], capped=True)
        us = WatchlistDiff(market="us", kept=["AAPL", "MSFT"])

        send_watchlist_update_report([jp, us])

        lines = _body(mock_send)
        self.assertIn("🛑 安全弁発動: 削除上限（10%）に達したため一部保留", lines)

        jp_idx = next(i for i, line in enumerate(lines) if "**JP**" in line)
        us_idx = next(i for i, line in enumerate(lines) if "**US**" in line)
        self.assertLess(jp_idx, us_idx)
        self.assertEqual(
            lines[jp_idx + 1 : us_idx],
            [
                "➖ 削除 (1銘柄): `9984`",
                "🛑 安全弁発動: 削除上限（10%）に達したため一部保留",
                "📋 合計: 1銘柄",
                "",  # 次の市場の見出しの "\n"
            ],
        )
        self.assertEqual(lines[us_idx + 1 :], ["📋 合計: 2銘柄"])


if __name__ == "__main__":
    unittest.main()
