# Quantum-VQA: A Variational-Quantum-Circuit Visual Question Answering Prototype

A minimal, fully runnable prototype that performs **Visual Question Answering
(VQA) through a Variational Quantum Circuit (VQC) bottleneck**. The architecture
is inspired by [QD-LLM (arXiv:2505.13205)](https://arxiv.org/abs/2505.13205)
— Quantum Knowledge Distillation for Large Language Models — and extends the
same idea from text classification to image-based VQA.

> **Status:** research prototype. Trains on a fully synthetic forensic-style
> VQA dataset that is generated on the fly, so the repo runs anywhere with no
> external downloads.

---

## What it does

Given a 64×64 RGB image and one of three natural-language questions, the model
answers:

| Question | Answer space |
|---|---|
| "Is this image real or fake?" | `real`, `fake` |
| "What manipulation type is present?" | `none`, `blur`, `noise`, `edge` |
| "Where is the artifact located?" | `none`, `top`, `bottom`, `center` |

The image is encoded by a tiny CNN, the question by an embedding table, the two
are fused and projected to **6 qubit rotation angles**. A 2-layer
**PennyLane Variational Quantum Circuit** processes the state, returns 6
Pauli-Z expectation values, and a per-question linear head produces the answer
logits.

```
Image ─► CNN ─┐
              ├─► Linear ─► sigmoid·π ─► VQC (6 qubits, 2 layers) ─► head ─► answer
Question ─► Embed ─┘
```

The quantum block has **24 variational parameters** (`2 layers × 6 qubits × 2
rotations`); gradients flow through it end-to-end via `qml.qnn.TorchLayer` with
`diff_method="backprop"`.

---

## Why it's "quantum VQA"

1. The classical pipeline forces a **6-dimensional bottleneck** that is
   processed by a parameterised quantum circuit (RY + RZ + ring-CNOT entanglers).
2. The same loss-function recipe used in QD-LLM (`CrossEntropy` + KL/JS-style
   soft distillation) can be plugged into `train.py` once a teacher is added
   (see the parent project's `DeepFake_VQA_KD_Plan.md`).
3. Replacing the VQC with a same-shape classical MLP is a one-line ablation
   inside `model.py` — useful to check that the quantum block contributes.

---

## Quick start

```bash
git clone https://github.com/hardiksharma6555/quantum-vqa.git
cd quantum-vqa
pip install -r requirements.txt

# Train (~1–2 minutes on CPU)
python train.py --epochs 5 --batch-size 32

# Ask the trained model questions about new images
python infer.py --ckpt checkpoints/qvqa.pt --n-samples 3
```

Expected output of `infer.py`:

```
=== Sample 0 (ground truth: auth=fake, manip=noise, loc=center) ===
  Q: Is this image real or fake?
  A: fake  (conf=0.92)  [OK]
  Q: What manipulation type is present?
  A: noise (conf=0.71)  [OK]
  Q: Where is the artifact located?
  A: center (conf=0.64) [OK]
```

---

## Repository layout

```
quantum-vqa/
├── model.py            # QuantumVQA model + PennyLane TorchLayer VQC
├── dataset.py          # SyntheticVQADataset (synthetic forensic VQA)
├── train.py            # Training loop
├── infer.py            # Interactive multi-question inference demo
├── requirements.txt
├── LICENSE             # MIT
└── README.md
```

---

## Extending to real deepfake VQA

This prototype is intentionally minimal so the quantum component is clear and
reproducible. To turn it into a real deepfake-VQA system:

1. Swap `ImageEncoder` for a frozen **CLIP ViT-L/14** with LayerNorm-only
   fine-tuning (GenD, arXiv:2508.06248).
2. Add a second forensic stream from **diffusion-inversion residuals**
   (DiffusionFake, NeurIPS 2024).
3. Replace the per-question linear heads with a **BLIP-2-style Q-Former + small
   LLM decoder** for free-form answer generation.
4. Add a **multi-teacher knowledge-distillation loss** — a specialist detector
   teacher (D3 / EfficientNet) and a multimodal LLM teacher (M2F2-Det / LLaVA).

See the full architecture in
[`../DeepFake_VQA_KD_Plan.md`](https://github.com/hardiksharma6555/quantum-vqa).

---

## References

- Li et al., *Quantum Knowledge Distillation for Large Language Models*,
  arXiv:2505.13205, 2025.
- Bergholm et al., *PennyLane: Automatic differentiation of hybrid
  quantum-classical computations*, arXiv:1811.04968.
- Antol et al., *VQA: Visual Question Answering*, ICCV 2015.

---

## License

MIT — see [`LICENSE`](LICENSE).
