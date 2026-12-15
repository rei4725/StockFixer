"""write_cli_text（表を出す CLI の書き出しの共有の部品）のテスト（#3398）。"""

from src.reporting.cli_output import write_cli_text


def test_writes_to_stdout_without_output(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_cli_text("a,b\n1,2\n", None)
    assert capsys.readouterr().out == "a,b\n1,2\n"
    assert list(tmp_path.iterdir()) == []


def test_writes_to_file_with_output(tmp_path, capsys):
    out = tmp_path / "out.csv"
    write_cli_text("| a |\n| --- |\nデータなし\n", str(out))
    assert capsys.readouterr().out == ""
    assert out.read_text(encoding="utf-8") == "| a |\n| --- |\nデータなし\n"


def test_file_has_no_carriage_return(tmp_path):
    out = tmp_path / "out.csv"
    write_cli_text("a,b\n1,2\n", str(out))
    data = out.read_bytes()
    assert b"\r" not in data
    assert data == b"a,b\n1,2\n"


def test_reads_stdout_at_call_time(monkeypatch):
    import io
    import sys

    buf = io.StringIO()
    monkeypatch.setattr(sys, "stdout", buf)
    write_cli_text("x\n", None)
    assert buf.getvalue() == "x\n"
