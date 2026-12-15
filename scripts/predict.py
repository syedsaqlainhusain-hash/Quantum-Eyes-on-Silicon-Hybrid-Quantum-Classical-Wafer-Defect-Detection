"""Predict defects for your own wafer map with the trained quantum model.

Usage:
    python scripts/predict.py wafer.csv            # CSV or text, one row per line, values 0/1/2
    python scripts/predict.py wafer.json           # {"map": [...]} or a list of rows
    python scripts/predict.py wafer.npy            # a NumPy array

0 = no die, 1 = passing die, 2 = failing die. Prints the result as JSON.
Uses models/wafer_qml.json, written by scripts/export_ui.py.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from wafer.features import extract_features
from wafer.quantum import QuantumClassifier
from wafer.tasks import ROOT

MODEL_FILE = ROOT / "models" / "wafer_qml.json"


def read_map(path):
    path = Path(path)
    if path.suffix == ".npy":
        grid = np.load(path, allow_pickle=False)
    elif path.suffix == ".json":
        data = json.loads(path.read_text())
        rows = data.get("map", data.get("wafer_map")) if isinstance(data, dict) else data
        grid = np.array([list(r) if isinstance(r, str) else r for r in rows], dtype=int)
    else:
        lines = [l.strip() for l in path.read_text().splitlines() if l.strip()]
        split = lambda l: l.replace(";", ",").replace(" ", ",").split(",") if any(s in l for s in ",; ") else list(l)
        grid = np.array([[int(v) for v in split(l) if v != ""] for l in lines])
    grid = np.asarray(grid, dtype=int)
    if grid.ndim != 2 or not np.isin(grid, [0, 1, 2]).all() or not (grid > 0).any():
        raise ValueError("expected a rectangular grid of 0, 1 and 2 with at least one die")
    return grid


def to_angles(reducer, features):
    z = (features - np.array(reducer["mean"])) / np.array(reducer["scale"]) - np.array(reducer["pca_mean"])
    p = np.array(reducer["components"]) @ z / np.sqrt(np.array(reducer["variance"]))
    return np.pi / 2 * np.tanh(p / 2)


def load_circuit(c):
    model = QuantumClassifier(c["qubits"], len(c["classes"]), c["layers"])
    state = {"weights": c["weights"], "scale": c["scale"], "readout.weight": c["readout_w"], "readout.bias": c["readout_b"]}
    model.load_state_dict({k: torch.tensor(v) for k, v in state.items()})
    return model.eval()


def predict(grid, model=None):
    model = model or json.loads(MODEL_FILE.read_text())
    features = extract_features(grid)
    probs = {}
    for task, circuit in model["circuits"].items():
        angles = to_angles(model["reducers"][task], features)
        with torch.no_grad():
            probs[task] = load_circuit(circuit)(torch.tensor(angles).float()[None]).softmax(1)[0].tolist()
    classes = model["circuits"]["determination"]["classes"]
    is_defect = probs["detection"][1] >= model["detection_threshold"]
    return {
        "verdict": "defect" if is_defect else "normal",
        "defect_probability": probs["detection"][1],
        "alarm_threshold": model["detection_threshold"],
        "defect_type": classes[int(np.argmax(probs["determination"]))] if is_defect else None,
        "defect_type_probabilities": dict(zip(classes, probs["determination"])),
        "wafer_size": list(grid.shape),
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(json.dumps(predict(read_map(sys.argv[1])), indent=2))
