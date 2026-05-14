"""
Quantum Visual Question Answering (QVQA) model.

Architecture:
    Image -> CNN encoder       \
                                 -> Fuse -> Linear -> sigmoid*pi
    Question -> Embedding      /                         |
                                                         v
                            PennyLane Variational Quantum Circuit
                                                         |
                                                         v
                            Multi-head answer classifier (per-question-type)

The quantum block is a 6-qubit, 2-layer ansatz wrapped in `qml.qnn.TorchLayer`
so gradients flow end-to-end through the simulator into the classical layers.
"""
from __future__ import annotations

import pennylane as qml
import torch
import torch.nn as nn
from pennylane.qnn import TorchLayer


N_QUBITS = 6
N_LAYERS = 2

_dev = qml.device("default.qubit", wires=N_QUBITS)


@qml.qnode(_dev, interface="torch", diff_method="backprop")
def _circuit(inputs, weights):
    # ---- Encoder: angle-encode classical features into qubit rotations ----
    # Use [..., i] so the same QNode works for both unbatched [F] and
    # batched [B, F] inputs (PennyLane parameter broadcasting).
    for i in range(N_QUBITS):
        qml.RX(inputs[..., i], wires=i)

    # ---- Variational ansatz: 2 layers of single-qubit rotations + ring CNOT ----
    for layer in range(N_LAYERS):
        for i in range(N_QUBITS):
            qml.RY(weights[layer, i, 0], wires=i)
            qml.RZ(weights[layer, i, 1], wires=i)
        for i in range(N_QUBITS - 1):
            qml.CNOT(wires=[i, i + 1])
        qml.CNOT(wires=[N_QUBITS - 1, 0])

    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]


def build_quantum_layer() -> TorchLayer:
    weight_shapes = {"weights": (N_LAYERS, N_QUBITS, 2)}
    return TorchLayer(_circuit, weight_shapes)


class ImageEncoder(nn.Module):
    """Tiny CNN encoder for 64x64 RGB inputs."""

    def __init__(self, out_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),  # 32x32
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),  # 16x16
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),  # 8x8
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class QuantumVQA(nn.Module):
    """Quantum Visual Question Answering model.

    Args:
        n_questions: number of distinct question templates the model supports.
        n_answer_classes: number of answer classes per question (assumed equal
            across questions for simplicity; pad unused slots if needed).
    """

    def __init__(self, n_questions: int = 3, n_answer_classes: int = 4):
        super().__init__()
        self.n_questions = n_questions
        self.n_answer_classes = n_answer_classes

        self.img_enc = ImageEncoder(out_dim=32)
        self.q_embed = nn.Embedding(n_questions, 32)
        self.fuse = nn.Linear(64, N_QUBITS)

        self.q_layer = build_quantum_layer()

        # One linear head per question type
        self.heads = nn.ModuleList(
            [nn.Linear(N_QUBITS, n_answer_classes) for _ in range(n_questions)]
        )

    def forward(self, image: torch.Tensor, question_id: torch.Tensor) -> torch.Tensor:
        """
        Args:
            image:        [B, 3, 64, 64]
            question_id:  [B] long tensor, values in [0, n_questions)
        Returns:
            logits: [B, n_answer_classes]
        """
        img_feat = self.img_enc(image)                       # [B, 32]
        q_feat = self.q_embed(question_id)                   # [B, 32]
        fused = torch.cat([img_feat, q_feat], dim=-1)        # [B, 64]
        angles = torch.sigmoid(self.fuse(fused)) * torch.pi  # [B, 6] in [0, pi]
        q_out = self.q_layer(angles)                         # [B, 6]

        # Route to the right answer head per sample
        all_logits = torch.stack([h(q_out) for h in self.heads], dim=1)  # [B, Q, C]
        gather_idx = question_id.view(-1, 1, 1).expand(-1, 1, all_logits.size(-1))
        return all_logits.gather(1, gather_idx).squeeze(1)  # [B, C]

    def n_quantum_params(self) -> int:
        return sum(p.numel() for n, p in self.q_layer.named_parameters())
