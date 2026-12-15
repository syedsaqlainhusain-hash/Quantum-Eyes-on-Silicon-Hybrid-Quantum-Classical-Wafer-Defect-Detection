"""Turn a wafer map into a fixed-length feature vector.

A wafer map is a 2-D integer array: 0 = no die, 1 = passing die, 2 = failing die.
Map sizes vary between products, so every feature is normalised by wafer size.
Angular features keep only magnitudes, so the vector changes little when the
wafer is rotated.
"""
import numpy as np
from scipy import ndimage

N_RINGS = 8
N_HARMONICS = 3
N_ANGLES = 12
N_BINS = 20

FEATURE_NAMES = (
    ["fail_rate"]
    + [f"ring{r}_fail_rate" for r in range(N_RINGS)]
    + [f"{zone}_harmonic{h}" for zone in ("inner", "outer") for h in range(1, N_HARMONICS + 1)]
    + ["proj_peak_max", "proj_peak_mean", "proj_peak_std", "proj_std_max", "proj_std_mean"]
    + ["n_regions", "largest_area", "largest_share", "largest_major", "largest_minor",
       "largest_elongation", "largest_radius", "largest_extent"]
)


def _safe_div(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)


def extract_features(wafer_map):
    m = np.asarray(wafer_map)
    rows, cols = np.nonzero(m > 0)
    if rows.size == 0:
        return np.zeros(len(FEATURE_NAMES))

    # Coordinates scaled so the wafer fills the unit disc, even when dies are not square.
    r0, r1, c0, c1 = rows.min(), rows.max(), cols.min(), cols.max()
    cy, cx = (r0 + r1) / 2, (c0 + c1) / 2
    hy, hx = max((r1 - r0) / 2, 0.5), max((c1 - c0) / 2, 0.5)
    y, x = (rows - cy) / hy, (cols - cx) / hx
    radius = np.hypot(x, y)
    theta = np.arctan2(y, x)
    fail = (m[rows, cols] == 2).astype(float)

    out = [fail.mean()]

    # Radial profile: equal-area rings, centre to edge.
    ring = np.minimum((np.minimum(radius, 1.0) ** 2 * N_RINGS).astype(int), N_RINGS - 1)
    out.extend(_safe_div(np.bincount(ring, fail, N_RINGS), np.bincount(ring, minlength=N_RINGS)))

    # Angular concentration: 0 when failures are spread evenly around the wafer.
    outer = radius > 0.75
    for zone in (~outer, outer):
        weight = fail[zone]
        total = weight.sum()
        for h in range(1, N_HARMONICS + 1):
            out.append(abs((weight * np.exp(1j * h * theta[zone])).sum()) / total if total else 0.0)

    # Projections along several directions (a light Radon transform): lines give sharp peaks.
    peaks, stds = [], []
    for a in np.arange(N_ANGLES) * np.pi / N_ANGLES:
        t = x * np.cos(a) + y * np.sin(a)
        b = np.clip(((t + 1) / 2 * N_BINS).astype(int), 0, N_BINS - 1)
        counts = np.bincount(b, minlength=N_BINS)
        rate = _safe_div(np.bincount(b, fail, N_BINS), counts)[counts >= 3]
        if rate.size == 0:
            rate = np.zeros(1)
        peaks.append(rate.max() - rate.mean())
        stds.append(rate.std())
    out += [max(peaks), np.mean(peaks), np.std(peaks), max(stds), np.mean(stds)]

    # Largest connected group of failing dies.
    labels, n = ndimage.label(m == 2, structure=np.ones((3, 3)))
    if n == 0:
        return np.array(out + [0.0] * 8)
    sizes = np.bincount(labels.ravel())[1:]
    sel = labels[rows, cols] == sizes.argmax() + 1
    px, py = x[sel], y[sel]
    area = sel.sum()
    if area > 1:
        ev = np.linalg.eigvalsh(np.cov(np.vstack([px, py])))
        minor, major = np.sqrt(np.clip(ev, 0, None))
    else:
        minor = major = 0.0
    bbox = (np.ptp(rows[sel]) + 1) * (np.ptp(cols[sel]) + 1)
    out += [np.log1p(n), area / rows.size, area / fail.sum(), major, minor,
            1 - minor / major if major > 0 else 0.0,
            np.hypot(px.mean(), py.mean()), area / bbox]
    return np.array(out, dtype=float)
