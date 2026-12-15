import numpy as np

from wafer.features import FEATURE_NAMES, extract_features


def blank(n=41):
    yy, xx = np.mgrid[:n, :n] - n // 2
    r = np.hypot(yy, xx) / (n // 2)
    return (r <= 1).astype(int), r, yy, xx


def feats(m):
    return dict(zip(FEATURE_NAMES, extract_features(m)))


def test_length_and_finite_on_edge_cases():
    disc, *_ = blank()
    one = disc.copy(); one[20, 20] = 2
    for m in (np.zeros((5, 5), int), disc, one, disc * 2, np.array([[2]])):
        v = extract_features(m)
        assert v.shape == (len(FEATURE_NAMES),) and np.isfinite(v).all()


def test_center_and_edge_ring_are_separated():
    disc, r, *_ = blank()
    center = feats(np.where(r < 0.3, 2, disc))
    edge = feats(np.where((r > 0.9) & (r <= 1), 2, disc))
    assert center["ring0_fail_rate"] > 0.5 > center["ring7_fail_rate"]
    assert edge["ring7_fail_rate"] > 0.5 > edge["ring0_fail_rate"]


def test_scratch_is_elongated_and_edge_loc_is_one_sided():
    disc, r, yy, xx = blank()
    scratch = feats(np.where((abs(yy) <= 0) & (abs(xx) < 12), 2, disc))
    assert scratch["largest_elongation"] > 0.9
    ring = feats(np.where((r > 0.85) & (r <= 1), 2, disc))
    loc = feats(np.where((r > 0.85) & (r <= 1) & (xx > 12), 2, disc))
    assert loc["outer_harmonic1"] > 0.8 > 0.1 > ring["outer_harmonic1"]


def test_rotation_by_90_degrees_changes_nothing():
    rng = np.random.default_rng(0)
    disc, *_ = blank()
    m = np.where((disc == 1) & (rng.random(disc.shape) < 0.2), 2, disc)
    a, b = extract_features(m), extract_features(np.rot90(m))
    assert np.allclose(a, b, atol=0.06)
