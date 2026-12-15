"""Time one training step of the quantum classifier for several qubit counts."""
import time

import pennylane as qml
import torch

torch.set_default_dtype(torch.float64)
LAYERS, BATCH = 3, 32


def build(n):
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        for layer in range(LAYERS):
            qml.AngleEmbedding(inputs, wires=range(n), rotation="Y")
            qml.StronglyEntanglingLayers(weights[layer : layer + 1], wires=range(n))
        return [qml.expval(qml.PauliZ(i)) for i in range(n)]

    return circuit


for n in (4, 6, 8, 10):
    circuit = build(n)
    w = torch.randn(LAYERS, n, 3, requires_grad=True)
    x = torch.rand(BATCH, n)
    times = []
    for _ in range(6):
        t = time.perf_counter()
        torch.stack(circuit(x, w)).pow(2).mean().backward()
        times.append(time.perf_counter() - t)
    step = sorted(times[1:])[2]
    print(f"{n:2d} qubits: {step * 1000:6.1f} ms per batch of {BATCH}, "
          f"{step * 5000 / BATCH:5.1f} s per epoch of 5000 wafers")
