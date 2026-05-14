# Quantum-VQA: Variational-Quantum-Circuit Visual Question Answering

[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c)](https://pytorch.org/)
[![PennyLane](https://img.shields.io/badge/PennyLane-0.36-7c3aed)](https://pennylane.ai/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Repo](https://img.shields.io/badge/GitHub-quantum--vqa-181717?logo=github)](https://github.com/hardiksharma6555/quantum-vqa)

A minimal, fully runnable prototype that performs **Visual Question Answering
(VQA) through a Variational Quantum Circuit (VQC) bottleneck**. The
architecture is inspired by
[QD-LLM (arXiv:2505.13205)](https://arxiv.org/abs/2505.13205) —
*Quantum Knowledge Distillation for Large Language Models* — and extends the
same idea from text classification to image-based VQA.

> **No external downloads. No GPU required. Trains end-to-end in ~1–2 minutes
> on a laptop CPU.**

A pre-trained checkpoint (`checkpoints/qvqa.pt`, ~108 KB) is included in the
repo so you can run inference immediately after cloning, without training first.

---

## Quick start

```bash
git clone https://github.com/hardiksharma6555/quantum-vqa.git
cd quantum-vqa
pip install -r requirements.txt

# (a) Run inference using the bundled pre-trained checkpoint
python infer.py --ckpt checkpoints/qvqa.pt --n-samples 3

# (b) Run the chain-of-thought reasoning demo
python cot_infer.py --ckpt checkpoints/qvqa.pt --n-samples 3

# (c) Or run the one-shot end-to-end demo (train -> infer -> save PNGs)
python demo.py
```

`demo.py` is the single command that proves the project works. It trains for
10 epochs, saves the best checkpoint, picks 4 fresh sample images, asks all
three forensic questions about each, prints the answers and confidences, and
writes the sample images to `samples/` so you can see exactly what the model
is reasoning about.

---

## What it does

Given a 64×64 RGB image and one of three natural-language questions, the model
answers:

| Question | Answer space |
|---|---|
| *"Is this image real or fake?"* | `real`, `fake` |
| *"What manipulation type is present?"* | `none`, `blur`, `noise`, `edge` |
| *"Where is the artifact located?"* | `none`, `top`, `bottom`, `center` |

```
Image  ─► CNN ──┐
                ├─► Linear ─► sigmoid·π ─► VQC (6 qubits, 2 layers) ─► head ─► answer
Question ─► Embed ┘
```

The quantum block has **24 variational parameters**
(`2 layers × 6 qubits × 2 rotations`); gradients flow through it end-to-end
via [`pennylane.qnn.TorchLayer`](https://docs.pennylane.ai/en/stable/code/api/pennylane.qnn.TorchLayer.html)
with `diff_method="backprop"`.

---

## Why it's "quantum VQA"

1. The classical pipeline forces a **6-dimensional bottleneck** that is
   processed by a parameterised quantum circuit (RY + RZ + ring-CNOT
   entanglers).
2. The same loss recipe used in QD-LLM
   (`CrossEntropy + KLDiv + JSDiv`) plugs into `train.py` once a teacher is
   added (see `DeepFake_VQA_KD_Plan.md` in the parent project).
3. Replacing the VQC with a same-shape classical MLP is a one-line ablation
   inside `model.py` — useful to verify that the quantum block contributes.

---

## Training recipe

`train.py` uses:
- **Adam** optimiser (lr=3e-3 default)
- **Cosine-annealing** learning-rate schedule
  ([`CosineAnnealingLR`](https://pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html)),
  decaying from `lr` to `lr / 100` over the full run
- Cross-entropy loss
- 60/20/20-style synthetic train/val/test split

```bash
python train.py --epochs 25 --batch-size 32 --lr 3e-3
```

## Chain-of-Thought (CoT) inference

`cot_infer.py` chains the three forensic questions into a single reasoning
pass:

```
Step 1 — "Where does the artifact appear?"     -> region
Step 2 — "What kind of manipulation is it?"    -> manipulation type
Step 3 — "Given (region, manip), real or fake?" -> verdict
Step 4 — assemble a natural-language explanation using all three answers
```

Example output:

```
=== Sample 0  (truth: auth=fake, manip=noise, loc=center) ===
  Step 1 — region :  center  (p=0.64)
  Step 2 — manip  :  noise   (p=0.71)
  Step 3 — verdict:  fake    (p=0.92)
  Explanation:
    "The model first localised an anomaly in the center region, then
     classified it as 'noise' (cue: high-frequency speckle inconsistent
     with natural sensor noise); the final verdict is therefore 'fake'."
```

This is "structured CoT": the quantum classifier is small and non-generative,
so we induce reasoning by **chaining its own intermediate answers** rather
than asking an LLM to think step-by-step. The same wiring can be replaced by
true token-level CoT once you swap in an actual LLM decoder.

---

## Sample output

After `python demo.py` (12 epochs, ~80 s CPU):

```
Sample 0  ->  samples/sample_0.png
  ground truth: auth=real, manip=none, loc=none
  Q: Is this image real or fake?
  A: real  (conf=0.72) [OK]
  Q: What manipulation type is present?
  A: none  (conf=0.72) [OK]
  Q: Where is the artifact located?
  A: none  (conf=0.76) [OK]

Sample 3  ->  samples/sample_3.png
  ground truth: auth=fake, manip=noise, loc=top
  Q: Is this image real or fake?
  A: fake  (conf=0.83) [OK]
  Q: What manipulation type is present?
  A: noise (conf=0.48) [OK]
  Q: Where is the artifact located?
  A: top   (conf=0.38) [OK]

Demo accuracy: 9/12 = 75.0%
```

Sample PNGs are written to `./samples/` (one per image).

---

## Repository layout

```
quantum-vqa/
├── model.py            # QuantumVQA model + PennyLane TorchLayer VQC
├── dataset.py          # SyntheticVQADataset (synthetic forensic VQA)
├── train.py            # Training loop (Adam + CE)
├── infer.py            # Interactive multi-question inference
├── cot_infer.py        # Chain-of-Thought structured forensic reasoning
├── demo.py             # One-shot: train -> save -> infer -> save PNGs
├── checkpoints/
│   └── qvqa.pt         # bundled pretrained checkpoint (108 KB)
├── samples/            # auto-populated by demo.py
├── requirements.txt
├── LICENSE             # MIT
└── README.md
```

---

## Running on Google Colab

```python
!git clone https://github.com/hardiksharma6555/quantum-vqa.git
%cd quantum-vqa
!pip install -q -r requirements.txt
!python demo.py
```

Open `samples/sample_*.png` from the Colab file browser to view the images
the model answered about.

---

## Extending to real deepfake VQA

This prototype is intentionally minimal so the quantum component is clear and
reproducible. To turn it into a real deepfake-VQA system, swap pieces in:

| Component | Current (prototype) | Real-system replacement |
|---|---|---|
| Image encoder | tiny 4-layer CNN | frozen [CLIP ViT-L/14](https://arxiv.org/abs/2103.00020) with LayerNorm tuning (GenD, [arXiv:2508.06248](https://arxiv.org/abs/2508.06248)) |
| Forensic stream | `none` | diffusion-inversion residual ([DiffusionFake, NeurIPS 2024](https://arxiv.org/abs/2410.04372)) |
| Question / answer | embedding + linear head | [BLIP-2 Q-Former](https://arxiv.org/abs/2301.12597) + TinyLLaMA / Phi-2 decoder |
| Loss | CE only | multi-teacher KD: CE + KL + JS (from QD-LLM) + token KD |

See the full plan in
[`../DeepFake_VQA_KD_Plan.md`](https://github.com/hardiksharma6555/quantum-vqa).

---

## References

- Li et al. (2025), *Quantum Knowledge Distillation for Large Language Models*,
  [arXiv:2505.13205](https://arxiv.org/abs/2505.13205).
- Bergholm et al., *PennyLane: Automatic differentiation of hybrid
  quantum-classical computations*,
  [arXiv:1811.04968](https://arxiv.org/abs/1811.04968).
- Antol et al. (2015), *VQA: Visual Question Answering*,
  [ICCV 2015](https://arxiv.org/abs/1505.00468).
- Radford et al. (2021), *Learning Transferable Visual Models From Natural
  Language Supervision* (CLIP),
  [arXiv:2103.00020](https://arxiv.org/abs/2103.00020).
- Li et al. (2023), *BLIP-2*,
  [arXiv:2301.12597](https://arxiv.org/abs/2301.12597).

---

## License

[MIT](LICENSE) — see `LICENSE` for the full text.
