"""Step 9: export real test wafers, trained circuit weights and scores for the 3D interface.

The interface re-runs the quantum circuit in the browser. Python's own predictions are
exported too, so the browser can show that both give the same answer.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from wafer.data import load_columns
from wafer.quantum import QuantumClassifier
from wafer.tasks import FEATURES_FILE, ROOT, load_task, make_reducer, split_by_lot, subsample
from train_compare import PER_CLASS

SEED, QUBITS, LAYERS, PER_LABEL, MAX_SIDE = 0, 8, 3, 18, 64
OUT = ROOT / "ui" / "data" / "demo.json"


def trained(task, n_classes):
    model = QuantumClassifier(QUBITS, n_classes, LAYERS)
    model.load_state_dict(torch.load(ROOT / "results" / f"quantum_{task}_seed{SEED}.pt"))
    return model.eval()


def summary(rows):
    out = {}
    for task in PER_CLASS:
        out[task] = []
        for name in dict.fromkeys(r["model"] for r in rows if r["task"] == task):
            rs = [r for r in rows if r["task"] == task and r["model"] == name]
            stat = lambda k: [float(np.mean([r[k] for r in rs])), float(np.std([r[k] for r in rs]))]
            out[task].append(dict(model=name, runs=len(rs), macro_f1=stat("macro_f1"), accuracy=stat("accuracy"),
                                  balanced_accuracy=stat("balanced_accuracy"), seconds=stat("train_seconds"),
                                  parameters=rs[0]["parameters"],
                                  confusion=np.sum([r["confusion"] for r in rs], 0).tolist()))
    return out


def main(comparison=ROOT / "results" / "comparison.json"):
    rows = json.loads(Path(comparison).read_text())
    d = np.load(FEATURES_FILE)
    X, label, names = d["X"], d["label"], [str(n) for n in d["names"]]

    pipes, models, classes = {}, {}, {}
    for task in PER_CLASS:
        Xt, y, lot, cls = load_task(task)
        tr, _, te = split_by_lot(y, lot, SEED)
        pipes[task] = make_reducer(QUBITS).fit(Xt[subsample(tr, y, PER_CLASS[task], SEED)])
        models[task], classes[task] = trained(task, len(cls)), cls
        if task == "detection":
            test_rows = te

    cols = load_columns()
    maps = cols["waferMap"][d["source_index"]]
    rng = np.random.default_rng(SEED)
    picked = []
    for name in ["none", *classes["determination"]]:
        ok = [i for i in test_rows if label[i] == name and max(maps[i].shape) <= MAX_SIDE]
        picked += list(rng.choice(ok, min(PER_LABEL, len(ok)), replace=False))

    wafers = []
    for i in picked:
        entry = dict(label=str(label[i]), lot=str(d["lot"][i]), map=["".join(map(str, r)) for r in maps[i]],
                     features=[round(float(v), 4) for v in pipes["detection"][0].transform(X[i : i + 1])[0]])
        for task in PER_CLASS:
            angles = pipes[task].transform(X[i : i + 1])
            with torch.no_grad():
                p = models[task](torch.as_tensor(angles).float()).softmax(1)[0]
            entry[task] = dict(angles=[round(float(v), 6) for v in angles[0]],
                               python_probs=[round(float(v), 6) for v in p])
        wafers.append(entry)

    det_threshold = next(r["threshold"] for r in rows
                         if r["task"] == "detection" and r["model"] == "Quantum" and r["seed"] == SEED)
    circuits = {
        task: dict(classes=classes[task], qubits=QUBITS, layers=LAYERS,
                   weights=m.weights.tolist(), scale=m.scale.tolist(),
                   readout_w=m.readout.weight.tolist(), readout_b=m.readout.bias.tolist())
        for task, m in models.items()
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(
        circuits=circuits, detection_threshold=det_threshold, feature_names=names, wafers=wafers,
        comparison=summary(rows),
        dataset=dict(total=811457, labelled=int(len(label)), defective=int((label != "none").sum()),
                     counts={k: int(v) for k, v in zip(*np.unique(label, return_counts=True))}),
    ), separators=(",", ":")))
    print(f"{len(wafers)} wafers exported to {OUT} ({OUT.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main(*sys.argv[1:])
