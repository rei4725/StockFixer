"""表を出す CLI の書き出しの共有の部品（#3398）。

run_*.py の表の CLI が、それぞれ同じ本文で写していた書き出し（--output があればそのファイル、
無ければ標準出力）を1か所に置く。表の文字列の作り方は各 CLI に残す。
"""

import sys
from typing import Optional


def write_cli_text(text: str, output: Optional[str]) -> None:
    """表の文字列を output のファイルに書く。output が無ければ標準出力に書く。

    ファイルは newline="" で開き、CSV の改行を Windows で CR 付きにしない。
    標準出力は import の時点で束ねず、呼んだ時点の sys.stdout に書く（capsys などの差し替えに従う）。
    """
    if output:
        with open(output, "w", encoding="utf-8", newline="") as f:
            f.write(text)
    else:
        sys.stdout.write(text)
