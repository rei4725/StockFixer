"""src.prediction.manager._get_git_sha が取れない理由をログに残すことのテスト（#2205）"""

import subprocess
import unittest
from unittest.mock import patch

from src.prediction.manager import _get_git_sha

_LOGGER = "src.prediction.manager"


class TestGetGitShaReasonLog(unittest.TestCase):
    def test_oserror_logs_one_line_and_returns_empty(self):
        with patch("src.prediction.manager.subprocess.run", side_effect=OSError("no git")):
            with self.assertLogs(_LOGGER, level="INFO") as cm:
                sha = _get_git_sha()
        self.assertEqual(sha, "")
        self.assertEqual(len(cm.output), 1)
        self.assertIn("OSError", cm.output[0])

    def test_timeout_logs_one_line_and_returns_empty(self):
        err = subprocess.TimeoutExpired(cmd=["git"], timeout=5)
        with patch("src.prediction.manager.subprocess.run", side_effect=err):
            with self.assertLogs(_LOGGER, level="INFO") as cm:
                sha = _get_git_sha()
        self.assertEqual(sha, "")
        self.assertEqual(len(cm.output), 1)
        self.assertIn("TimeoutExpired", cm.output[0])

    def test_nonzero_returncode_logs_one_line_and_returns_empty(self):
        completed = subprocess.CompletedProcess(
            args=["git"],
            returncode=128,
            stdout="",
            stderr="fatal: not a git repository\nsecond line",
        )
        with patch("src.prediction.manager.subprocess.run", return_value=completed):
            with self.assertLogs(_LOGGER, level="INFO") as cm:
                sha = _get_git_sha()
        self.assertEqual(sha, "")
        self.assertEqual(len(cm.output), 1)
        self.assertIn("returncode=128", cm.output[0])
        self.assertIn("fatal: not a git repository", cm.output[0])
        self.assertNotIn("second line", cm.output[0])

    def test_success_returns_sha_without_log(self):
        completed = subprocess.CompletedProcess(
            args=["git"], returncode=0, stdout="abc1234\n", stderr=""
        )
        with patch("src.prediction.manager.subprocess.run", return_value=completed):
            with self.assertNoLogs(_LOGGER, level="INFO"):
                sha = _get_git_sha()
        self.assertEqual(sha, "abc1234")


if __name__ == "__main__":
    unittest.main()
