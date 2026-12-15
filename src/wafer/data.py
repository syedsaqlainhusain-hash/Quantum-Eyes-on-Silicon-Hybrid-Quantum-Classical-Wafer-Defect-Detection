"""Safe reader for the WM-811K pickle.

Unpickling can execute arbitrary code, and this file was written by an old pandas
version. This reader allows only the handful of names needed to rebuild arrays and
replaces the pandas classes with inert stand-ins, so nothing else can run.
"""
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW_FILE = ROOT / "data" / "raw" / "extracted" / "MIR-WM811K" / "Python" / "WM811K.pkl"


class _Stub:
    def __init__(self, *args, **kwargs):
        self.args = args

    def __setstate__(self, state):
        self.state = state


def _frombuffer(buf, dtype, shape, order):
    return np.frombuffer(buf, dtype=dtype).reshape(shape, order=order)


def _new_index(cls, data):
    return data


def _block(values, placement, ndim):
    return values, placement


_ALLOWED = {
    ("pandas.core.frame", "DataFrame"): _Stub,
    ("pandas.core.internals.managers", "BlockManager"): _Stub,
    ("pandas._libs.internals", "_unpickle_block"): _block,
    ("pandas.core.indexes.base", "_new_Index"): _new_index,
    ("pandas.core.indexes.base", "Index"): _Stub,
    ("pandas.core.indexes.range", "RangeIndex"): _Stub,
    ("numpy", "ndarray"): np.ndarray,
    ("numpy", "dtype"): np.dtype,
    ("builtins", "slice"): slice,
}
for _mod in ("numpy.core", "numpy._core"):
    _ALLOWED[(_mod + ".multiarray", "_reconstruct")] = np._core.multiarray._reconstruct
    _ALLOWED[(_mod + ".multiarray", "scalar")] = np._core.multiarray.scalar
    _ALLOWED[(_mod + ".numeric", "_frombuffer")] = _frombuffer


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        try:
            return _ALLOWED[(module, name)]
        except KeyError:
            raise pickle.UnpicklingError(f"blocked: {module}.{name}") from None


def load_columns(path=RAW_FILE):
    """Return {column name: 1-D array} for the stored table."""
    with open(path, "rb") as f:
        manager = _SafeUnpickler(f).load().state["_mgr"]
    blocks, axes = manager.args
    names = list(axes[0]["data"])
    columns = {}
    for values, placement in blocks:
        where = range(len(names))[placement] if isinstance(placement, slice) else placement
        for row, col in zip(np.atleast_2d(values), where):
            columns[names[col]] = row
    return columns


def clean_label(value):
    """Labels are stored as strings or nested arrays such as [['Center']]; empty = unlabelled."""
    flat = np.asarray(value).ravel()
    return str(flat[0]).strip() if flat.size else ""
