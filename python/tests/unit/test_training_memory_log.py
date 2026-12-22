"""統合の学習の段ごとのメモリの行（#3808）。"""

import logging

from src.prediction.training_memory_log import log_training_memory


def test_logs_rss_and_cgroup_in_mib(tmp_path, caplog):
    status = tmp_path / "status"
    status.write_text("Name:\tpython\nVmRSS:\t 2048 kB\n", encoding="utf-8")
    current = tmp_path / "memory.current"
    current.write_text(str(3 * 1024 * 1024) + "\n", encoding="utf-8")
    limit = tmp_path / "memory.max"
    limit.write_text(str(8 * 1024 * 1024 * 1024) + "\n", encoding="utf-8")

    with caplog.at_level(logging.INFO, logger="src.prediction.training_memory_log"):
        log_training_memory("prepare_start", str(status), str(current), str(limit))

    assert (
        "stage=prepare_start rss_mib=2.0 cgroup_current_mib=3.0 cgroup_max_mib=8192.0"
        in caplog.text
    )


def test_unreadable_values_are_null_and_do_not_raise(tmp_path, caplog):
    missing = str(tmp_path / "missing")
    limit = tmp_path / "memory.max"
    limit.write_text("max\n", encoding="utf-8")

    with caplog.at_level(logging.INFO, logger="src.prediction.training_memory_log"):
        log_training_memory("train_start", missing, missing, str(limit))

    assert "rss_mib=null cgroup_current_mib=null cgroup_max_mib=null" in caplog.text


def test_rss_line_without_number_is_null(tmp_path, caplog):
    status = tmp_path / "status"
    status.write_text("VmRSS:\t abc kB\n", encoding="utf-8")
    missing = str(tmp_path / "missing")

    with caplog.at_level(logging.INFO, logger="src.prediction.training_memory_log"):
        log_training_memory("load_done", str(status), missing, missing)

    assert "rss_mib=null" in caplog.text
