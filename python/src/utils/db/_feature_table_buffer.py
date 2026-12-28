"""stock_features の全件の読み込みの塊を、先に取った float32 の配列に直に書く（#3918）。

塊の表を溜めて pd.concat でつなぐと、その間は表2枚分を持つ。float32 の列は列のまとまり
ごとの配列に書き、最後にそのまま表にする。まとまりを分けるのは、後の段が写し終えた列から
順に捨てられるようにするためである。
"""

from itertools import groupby

import numpy as np
import pandas as pd

# 1つの配列に入れる列の数
_BLOCK_COLUMNS = 64
_FLOAT32 = np.dtype("float32")


class FeatureTableBuffer:
    """同じ列と型の塊を順に受け取り、pd.concat(塊, ignore_index=True) と同じ表を作る。"""

    def __init__(self, first: pd.DataFrame, n_rows: int) -> None:
        """first は列の名前・並び・型を決める塊（書き込みはしない）。n_rows は行の数の見込み。"""
        self._size = 0
        self._capacity = max(n_rows, len(first))
        # 列の並びを変えずに、続く float32 の列を _BLOCK_COLUMNS 列までまとめる
        self._groups: list[tuple[bool, list]] = []
        for is_float32, run in groupby(first.columns, key=lambda c: first[c].dtype == _FLOAT32):
            names = list(run)
            for start in range(0, len(names), _BLOCK_COLUMNS):
                self._groups.append((is_float32, names[start : start + _BLOCK_COLUMNS]))
        self._blocks = [
            np.empty((len(names), self._capacity), dtype=_FLOAT32)
            for is_float32, names in self._groups
            if is_float32
        ]
        self._other_names = [
            n for is_float32, names in self._groups if not is_float32 for n in names
        ]
        self._others: list[pd.DataFrame] = []

    def append(self, chunk: pd.DataFrame) -> None:
        end = self._size + len(chunk)
        if end > self._capacity:
            self._grow(end)
        float_groups = [names for is_float32, names in self._groups if is_float32]
        for block, names in zip(self._blocks, float_groups):
            block[:, self._size : end] = chunk[names].to_numpy().T
        # float32 でない列は少ないので、今までどおり塊をつなぐ
        self._others.append(chunk[self._other_names].copy())
        self._size = end

    def _grow(self, needed: int) -> None:
        """数えた後に行が増えたとき、配列を1つずつ広げる。"""
        self._capacity = needed + needed // 20
        for i, block in enumerate(self._blocks):
            wider = np.empty((block.shape[0], self._capacity), dtype=_FLOAT32)
            wider[:, : self._size] = block[:, : self._size]
            self._blocks[i] = wider

    def to_frame(self) -> pd.DataFrame:
        """溜めた行を1枚の表にする。配列は写さずに渡すので、呼ぶのは1度だけにする。"""
        others = pd.concat(self._others, ignore_index=True)
        self._others.clear()
        blocks = iter(self._blocks)
        parts = [
            (
                pd.DataFrame(
                    next(blocks)[:, : self._size].T, columns=names, index=others.index, copy=False
                )
                if is_float32
                else others[names]
            )
            for is_float32, names in self._groups
        ]
        self._blocks = []
        return pd.concat(parts, axis=1)
