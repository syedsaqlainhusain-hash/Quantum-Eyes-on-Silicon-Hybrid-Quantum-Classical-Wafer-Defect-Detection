"""Task definitions, leak-free splits and the feature pipeline shared by every model."""
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
FEATURES_FILE = ROOT / "data" / "processed" / "features.npz"

NORMAL = "none"
DEFECTS = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]


def load_task(task):
    """Return X, y, lot and class names.

    detection:     every labelled wafer, 0 = normal, 1 = defective
    determination: defective wafers only, one class per defect type
    """
    d = np.load(FEATURES_FILE, allow_pickle=False)
    X, label, lot = d["X"], d["label"], d["lot"]
    if task == "detection":
        return X, (label != NORMAL).astype(int), lot, ["normal", "defect"]
    if task == "determination":
        keep = label != NORMAL
        y = np.array([DEFECTS.index(v) for v in label[keep]])
        return X[keep], y, lot[keep], DEFECTS
    raise ValueError(f"unknown task: {task}")


def split_by_lot(y, lot, seed=0):
    """60/20/20 train/validation/test. Wafers from one lot never cross a boundary,
    because wafers made together look alike and would leak the answer."""
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    parts = [test for _, test in folds.split(np.zeros(len(y)), y, lot)]
    return np.concatenate(parts[2:]), parts[1], parts[0]


def subsample(idx, y, per_class, seed=0):
    """At most per_class examples of each class, so rare classes are not drowned out."""
    rng = np.random.default_rng(seed)
    picked = []
    for c in np.unique(y[idx]):
        members = idx[y[idx] == c]
        picked.append(rng.choice(members, min(per_class, members.size), replace=False))
    return rng.permutation(np.concatenate(picked))


def _to_angle(Z):
    return np.pi / 2 * np.tanh(Z / 2)


def make_reducer(n_components):
    """Scale, compress to one value per qubit, then map to rotation angles in (-pi/2, pi/2)."""
    return make_pipeline(
        StandardScaler(), PCA(n_components, whiten=True, random_state=0), FunctionTransformer(_to_angle)
    )
