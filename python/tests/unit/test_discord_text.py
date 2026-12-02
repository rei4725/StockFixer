"""ユニットテスト: discord_text"""

import unittest

from src.reporting.discord.discord_text import (
    fit_lines,
    split_text_chunks,
    truncate_text,
)


class TestSplitTextChunks(unittest.TestCase):
    def test_splits_long_line_without_preserving_lines(self):
        chunks = split_text_chunks("12345", limit=2, preserve_lines=False)

        self.assertEqual(chunks, ["12", "34", "5"])

    def test_preserves_lines_when_possible(self):
        chunks = split_text_chunks("aa\nbb\ncc", limit=5, preserve_lines=True)

        self.assertEqual(chunks, ["aa\nbb", "cc"])

    def test_short_text_returns_single_chunk(self):
        chunks = split_text_chunks("hello", limit=100)
        self.assertEqual(chunks, ["hello"])

    def test_line_exceeding_limit_is_split_recursively(self):
        long_line = "A" * 10
        chunks = split_text_chunks(long_line, limit=4, preserve_lines=True)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 4)
        self.assertEqual("".join(chunks), long_line)

    def test_mixed_normal_and_long_lines(self):
        text = "short\n" + "X" * 10 + "\nend"
        chunks = split_text_chunks(text, limit=6, preserve_lines=True)
        reconstructed = "\n".join(chunks)
        self.assertIn("short", reconstructed)
        self.assertIn("end", reconstructed)


class TestTruncateText(unittest.TestCase):
    def test_truncate_text_table(self):
        # (text, limit, expected) 期待の値は入力から手で数えた
        cases = [
            ("abc", 3, "abc"),  # limit ちょうどはそのまま
            ("abc", 5, "abc"),  # limit 未満はそのまま
            ("abcdef", 4, "abc…"),  # 超えると limit-1 字 + 「…」
            ("abcdef", 1, "…"),  # limit 1 なら「…」だけ
            ("abc", 0, ""),  # limit 0 は空
            ("abc", -1, ""),  # limit が負でも空
        ]
        for text, limit, expected in cases:
            with self.subTest(text=text, limit=limit):
                result = truncate_text(text, limit)
                self.assertEqual(result, expected)
                if len(text) > limit > 0:
                    self.assertEqual(len(result), limit)
                    self.assertTrue(result.endswith("…"))


class TestFitLines(unittest.TestCase):
    LINES = ["A" * 10, "B" * 10, "C" * 10, "D" * 10, "E" * 10]

    def test_fits_returns_joined_lines(self):
        # "aa\nbb" は 5 字で limit 5 にちょうど収まる
        self.assertEqual(fit_lines(["aa", "bb"], limit=5), "aa\nbb")
        self.assertEqual(fit_lines(["aa", "bb"], limit=100, unit="銘柄"), "aa\nbb")

    def test_overflow_keeps_head_and_writes_omitted_count(self):
        # 10 字の行が5つ、limit 40。
        # 予約の字数: 「\n…ほか 5 行を省略」は 11 字、「\n…ほか 5 銘柄を省略」は 12 字。
        # 1行目 10+11=21、2行目 10+11+11=32 で収まり、3行目 21+11+11=43 で超える。
        # （銘柄は 22・33・44 で同じく2行を残す）→ 省いた行は 3。
        cases = [
            ("行", "…ほか 3 行を省略", 32),
            ("銘柄", "…ほか 3 銘柄を省略", 33),
        ]
        for unit, note, expected_len in cases:
            with self.subTest(unit=unit):
                if unit == "行":
                    result = fit_lines(self.LINES, limit=40)
                else:
                    result = fit_lines(self.LINES, limit=40, unit=unit)
                self.assertEqual(result, "A" * 10 + "\n" + "B" * 10 + "\n" + note)
                self.assertEqual(len(result), expected_len)
                self.assertLessEqual(len(result), 40)
                self.assertTrue(result.endswith(note))

    def test_first_line_alone_exceeds_limit(self):
        # 1行目が 50 字で limit 20 を1行だけで超える。行は2つ。
        # 「…ほか 2 行を省略」は 10 字 → 本文は 20-10-1=9 字（X が 8 字 + 「…」）。
        # 「…ほか 2 銘柄を省略」は 11 字 → 本文は 20-11-1=8 字（X が 7 字 + 「…」）。
        lines = ["X" * 50, "short"]
        cases = [
            ("行", "X" * 8 + "…\n…ほか 2 行を省略"),
            ("銘柄", "X" * 7 + "…\n…ほか 2 銘柄を省略"),
        ]
        for unit, expected in cases:
            with self.subTest(unit=unit):
                result = fit_lines(lines, limit=20, unit=unit)
                self.assertEqual(result, expected)
                self.assertEqual(len(result), 20)
                self.assertTrue(result.endswith(f"…ほか {len(lines)} {unit}を省略"))


if __name__ == "__main__":
    unittest.main()
