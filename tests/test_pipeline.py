import numpy as np
import torch

from wafer.quantum import QuantumClassifier
from wafer.tasks import make_reducer, split_by_lot, subsample


def test_no_lot_crosses_a_split():
    rng = np.random.default_rng(0)
    lot = rng.integers(0, 200, 4000)
    y = rng.integers(0, 3, 4000)
    parts = split_by_lot(y, lot)
    assert sorted(np.concatenate(parts)) == list(range(4000))
    sets = [set(lot[p]) for p in parts]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])


def test_subsample_caps_each_class():
    y = np.array([0] * 100 + [1] * 5)
    idx = subsample(np.arange(105), y, 20)
    assert np.bincount(y[idx]).tolist() == [20, 5]


def test_angles_are_bounded():
    X = np.random.default_rng(0).normal(size=(200, 10)) * 100
    Z = make_reducer(4).fit(X).transform(X)
    assert Z.shape == (200, 4) and np.abs(Z).max() <= np.pi / 2


def test_quantum_model_learns_xor():
    torch.manual_seed(0)
    x = torch.rand(128, 2) * 2 - 1
    y = (x[:, 0] * x[:, 1] > 0).long()
    model = QuantumClassifier(2, 2)
    opt = torch.optim.Adam(model.parameters(), 0.05)
    for _ in range(120):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(model(x), y).backward()
        opt.step()
    assert (model(x).argmax(1) == y).float().mean() > 0.9
