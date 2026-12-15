"""Step 2-3: load WM-811K, keep labelled wafers, extract features, save to data/processed."""
import os
import time
from concurrent.futures import ProcessPoolExecutor

import matplotlib
import numpy as np

from wafer.data import clean_label, load_columns
from wafer.features import FEATURE_NAMES, extract_features
from wafer.tasks import DEFECTS, FEATURES_FILE, NORMAL, ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402


def plot_examples(maps, label):
    rng = np.random.default_rng(3)
    fig, axes = plt.subplots(3, 3, figsize=(8, 8.6))
    colours = ListedColormap(["#ffffff", "#c9d6e2", "#c0392b"])
    for ax, name in zip(axes.flat, [NORMAL] + DEFECTS):
        big = [i for i in np.flatnonzero(label == name) if min(maps[i].shape) >= 25]
        ax.imshow(maps[rng.choice(big)], cmap=colours, vmin=0, vmax=2, interpolation="nearest", aspect="auto")
        ax.set_title("Normal" if name == NORMAL else name)
        ax.axis("off")
    fig.suptitle("WM-811K example wafers (red = failing die)")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "example_wafers.png", dpi=130)


def main():
    cols = load_columns()
    label = np.array([clean_label(v) for v in cols["failureType"]])
    keep = np.flatnonzero(np.isin(label, [NORMAL] + DEFECTS))
    maps = [cols["waferMap"][i] for i in keep]
    label = label[keep]
    lot = np.array([str(v) for v in cols["lotName"][keep]])
    split = np.array([clean_label(v) for v in cols["trainTestLabel"][keep]])
    plot_examples(maps, label)

    t = time.time()
    with ProcessPoolExecutor(max(1, os.cpu_count() // 2)) as pool:
        X = np.stack(list(pool.map(extract_features, maps, chunksize=500)))
    assert np.isfinite(X).all()
    FEATURES_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FEATURES_FILE, X=X.astype(np.float32), label=label, lot=lot,
                        original_split=split, names=np.array(FEATURE_NAMES), source_index=keep)
    print(f"{len(X)} wafers, {X.shape[1]} features, {len(set(lot))} lots, {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
