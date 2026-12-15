"""Steps 4-7: train the classical baselines and the quantum model on identical data.

Every model except the "28 features" reference sees the same 8 inputs, the same training
wafers and the same test wafers. Choices are made on validation data; test data is only scored.
"""
import argparse
import copy
import json
import time

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.svm import SVC
from torch import nn

from wafer.quantum import QuantumClassifier
from wafer.tasks import ROOT, load_task, make_reducer, split_by_lot, subsample

PER_CLASS = {"detection": 2500, "determination": 600}
MLP_HIDDEN = {"detection": 10, "determination": 9}  # sized to match the quantum parameter count


def probabilities(model, Z, batch=2048):
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(b).softmax(1).numpy() for b in torch.as_tensor(Z).float().split(batch)])


def fit_torch(model, Z, y, Zv, yv, n_classes, epochs, lr, seed, tag):
    """Adam with class weights; keeps the epoch with the best validation macro F1."""
    Z, y = torch.as_tensor(Z).float(), torch.as_tensor(y)
    weight = len(y) / (n_classes * torch.bincount(y, minlength=n_classes).float())
    loss_fn = nn.CrossEntropyLoss(weight)
    opt = torch.optim.Adam(model.parameters(), lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    gen = torch.Generator().manual_seed(seed)
    best, state = -1.0, None
    for epoch in range(epochs):
        model.train()
        for b in torch.randperm(len(y), generator=gen).split(64):
            opt.zero_grad()
            loss_fn(model(Z[b]), y[b]).backward()
            opt.step()
        sched.step()
        score = f1_score(yv, probabilities(model, Zv).argmax(1), average="macro")
        if score > best:
            best, state = score, copy.deepcopy(model.state_dict())
        if tag and (epoch + 1) % 5 == 0:
            print(f"  {tag} epoch {epoch + 1}: validation macro F1 {score:.3f}, best {best:.3f}", flush=True)
    model.load_state_dict(state)
    return model


def best_threshold(p, y):
    """Training data is balanced but real data is not, so the alarm level is set on validation."""
    grid = np.linspace(0.05, 0.99, 95)
    return grid[np.argmax([f1_score(y, p >= t) for t in grid])]


def evaluate(task, pv, yv, pt, yt):
    if task == "detection":
        t = best_threshold(pv[:, 1], yv)
        pred = (pt[:, 1] >= t).astype(int)
    else:
        pred = pt.argmax(1)
    m = {"accuracy": accuracy_score(yt, pred), "balanced_accuracy": balanced_accuracy_score(yt, pred),
         "macro_f1": f1_score(yt, pred, average="macro")}
    if task == "detection":
        m |= {"threshold": t, "defect_precision": precision_score(yt, pred),
              "defect_recall": recall_score(yt, pred), "defect_f1": f1_score(yt, pred)}
    return {k: float(v) for k, v in m.items()}, confusion_matrix(yt, pred).tolist()


def run(task, seed, n_qubits, n_layers, epochs):
    X, y, lot, names = load_task(task)
    tr, va, te = split_by_lot(y, lot, seed)
    tr = subsample(tr, y, PER_CLASS[task], seed)
    small = np.random.default_rng(seed).choice(va, min(4000, va.size), replace=False)
    reducer = make_reducer(n_qubits).fit(X[tr])
    Z = {k: reducer.transform(X[i]) for k, i in dict(tr=tr, va=va, te=te, small=small).items()}
    k = len(names)

    def sk(model, full=False):
        a, b, c = (X[tr], X[va], X[te]) if full else (Z["tr"], Z["va"], Z["te"])
        model.fit(a, y[tr])
        return lambda: (model.predict_proba(b), model.predict_proba(c)), None

    def net(make, n_epochs, lr, tag):
        torch.manual_seed(seed)
        model = make()
        fit_torch(model, Z["tr"], y[tr], Z["small"], y[small], k, n_epochs, lr, seed, tag)
        if tag:
            torch.save(model.state_dict(), ROOT / "results" / f"quantum_{task}_seed{seed}.pt")
        size = sum(p.numel() for p in model.parameters())
        return lambda: (probabilities(model, Z["va"]), probabilities(model, Z["te"])), size

    h = MLP_HIDDEN[task]
    models = {
        "Logistic regression": lambda: sk(LogisticRegression(max_iter=2000, class_weight="balanced")),
        "SVM (RBF)": lambda: sk(SVC(C=10, class_weight="balanced", probability=True, random_state=seed)),
        "Random forest": lambda: sk(RandomForestClassifier(300, class_weight="balanced", n_jobs=-1, random_state=seed)),
        "Small neural net": lambda: net(
            lambda: nn.Sequential(nn.Linear(n_qubits, h), nn.Tanh(), nn.Linear(h, k)), epochs, 0.02, None),
        "Quantum": lambda: net(lambda: QuantumClassifier(n_qubits, k, n_layers), epochs, 0.02, f"{task} seed {seed}"),
        "Random forest, all 28 features": lambda: sk(
            RandomForestClassifier(300, class_weight="balanced", n_jobs=-1, random_state=seed), full=True),
    }
    rows = []
    for name, fit in models.items():
        t = time.time()
        predict, size = fit()
        seconds = time.time() - t
        metrics, cm = evaluate(task, *[v for p, i in zip(predict(), (va, te)) for v in (p, y[i])])
        rows.append(dict(task=task, seed=seed, model=name, train_seconds=seconds, parameters=size,
                         n_train=len(tr), n_test=len(te), classes=names, confusion=cm, **metrics))
        print(f"{task} seed {seed} | {name:31s} macro F1 {metrics['macro_f1']:.3f}  "
              f"accuracy {metrics['accuracy']:.3f}  {seconds:6.1f} s", flush=True)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--qubits", type=int, default=8)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--out", default="comparison.json")
    a = ap.parse_args()
    results = []
    for seed in range(a.seeds):
        for task in PER_CLASS:
            results += run(task, seed, a.qubits, a.layers, a.epochs)
            (ROOT / "results" / a.out).write_text(json.dumps(results, indent=1))
    print("ALL DONE")
