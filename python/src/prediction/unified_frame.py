"""統合モデルの学習の大きな表を、写しを重ねずに選ぶ道具（unified_model_pipeline から分けた、#2134）。"""

from itertools import groupby
from typing import Optional

import numpy as np
import pandas as pd

# NaN の確かめと、元の列を捨てながらの写しで、1度に扱う列の数
_VALID_CHUNK_COLUMNS = 64


def rows_without_nan(df: pd.DataFrame, columns: list) -> pd.Series:
    """columns のどれも NaN でない行を True にする。列のまとまりごとに見て、全列の写しを作らない。"""
    valid = pd.Series(True, index=df.index)
    for start in range(0, len(columns), _VALID_CHUNK_COLUMNS):
        valid &= df[columns[start : start + _VALID_CHUNK_COLUMNS]].notna().all(axis=1)
    return valid


def release_columns(df: pd.DataFrame, names: list) -> None:
    """names の列を df から消す。

    DataFrame.drop は、飛び飛びの列を残すとき残りの列を写す。del は写さずに外すので、
    同じ配列の列がすべて消えたところでメモリが返る。
    """
    for name in names:
        del df[name]


def take_rows(df: pd.DataFrame, positions: np.ndarray, release: bool = False) -> pd.DataFrame:
    """df.iloc[positions] と同じ表を返す。

    release=True なら、写し終えた列を df から消しながら進み、表2枚を同時に持たない（#3918）。
    df は列の無い表になるので、呼び手がもう使わない表にだけ使う。
    """
    if not release:
        return df.iloc[positions]
    parts = []
    while len(df.columns):
        head = df.iloc[:, :_VALID_CHUNK_COLUMNS]
        parts.append(head.iloc[positions])
        names = list(head.columns)
        del head
        release_columns(df, names)
    return pd.concat(parts, axis=1) if parts else df.iloc[positions]


def select_rows_and_columns(
    df: pd.DataFrame,
    rows: pd.Series,
    columns: list,
    order: Optional[np.ndarray] = None,
    release: bool = False,
) -> pd.DataFrame:
    """df[columns][rows] と同じ表を、返す表のほかに大きな写しを作らずに作る。

    行と列を順に選ぶと、途中の写しがもう1枚できる。並びの続く同じ型の列を1つの配列に
    直に書き込み、その配列をそのまま表にする。

    order は、選んだ行の中での並べ替えの位置。渡すと結果は .iloc[order] と同じになる。
    release=True なら、写し終えた列を df から消しながら進む（#3918）。
    """
    positions = np.flatnonzero(rows.to_numpy(dtype=bool))
    if order is not None:
        positions = positions[order]
    index = df.index[positions]
    parts = []
    for dtype, group in groupby(columns, key={c: df[c].dtype for c in columns}.__getitem__):
        names = list(group)
        if not isinstance(dtype, np.dtype):
            parts.append(df[names].iloc[positions])
            continue
        block = np.empty((len(names), len(index)), dtype=dtype)
        for start in range(0, len(names), _VALID_CHUNK_COLUMNS):
            chunk = names[start : start + _VALID_CHUNK_COLUMNS]
            for i, name in enumerate(chunk, start):
                block[i] = df[name].to_numpy()[positions]
            if release:
                release_columns(df, chunk)
        parts.append(pd.DataFrame(block.T, index=index, columns=names, copy=False))
    if not parts:
        return df[columns].iloc[positions]
    return pd.concat(parts, axis=1) if len(parts) > 1 else parts[0]
