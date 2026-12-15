"""Hybrid quantum-classical classifier: angle encoding, trainable circuit, linear read-out."""
import math

import pennylane as qml
import torch
from torch import nn


class QuantumClassifier(nn.Module):
    def __init__(self, n_qubits, n_classes, n_layers=3):
        super().__init__()
        dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(inputs, weights, scale):
            # Re-uploading the data in each layer lets the circuit fit richer functions.
            for layer in range(n_layers):
                qml.AngleEmbedding(inputs * scale[layer], wires=range(n_qubits), rotation="Y")
                qml.StronglyEntanglingLayers(weights[layer : layer + 1], wires=range(n_qubits))
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        self.circuit = circuit
        self.weights = nn.Parameter(0.1 * math.pi * torch.randn(n_layers, n_qubits, 3))
        self.scale = nn.Parameter(torch.ones(n_layers, n_qubits))
        self.readout = nn.Linear(n_qubits, n_classes)

    def forward(self, x):
        z = torch.stack(self.circuit(x, self.weights, self.scale), dim=-1)
        return self.readout(z.to(x.dtype))
