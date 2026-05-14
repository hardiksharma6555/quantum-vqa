"""
One-shot end-to-end demo: train -> save -> infer -> save sample images.

This is the single command a new user should run to verify the project works:

    python demo.py

It will:
  1. Train the Quantum-VQA model for 10 epochs on the synthetic dataset
     (~1-2 minutes on a CPU)
  2. Save the checkpoint to `checkpoints/qvqa.pt`
  3. Pick 4 fresh sample images and ask all three forensic questions
     about each
  4. Save each sample as a PNG into `samples/` so the user can see
     what the model is actually answering about

No external downloads. No GPU needed.
"""
from __future__ import annotations

import os
import sys

import torch
from PIL import Image

from dataset import QUESTIONS, SyntheticVQADataset, decode_answer
from model import QuantumVQA
from train import evaluate  # reuse
import torch.nn as nn
from torch.utils.data import DataLoader


SAMPLES_DIR = "samples"
CKPT = "checkpoints/qvqa.pt"


def train_quick(epochs: int = 10, batch_size: int = 32) -> QuantumVQA:
    torch.manual_seed(42)
    device = torch.device("cpu")
    train_ds = SyntheticVQADataset(size=1500, seed=42)
    val_ds = SyntheticVQADataset(size=300, seed=43)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size)

    model = QuantumVQA(n_questions=len(QUESTIONS), n_answer_classes=4).to(device)
    print(f"Total params:    {sum(p.numel() for p in model.parameters()):,}")
    print(f"Quantum params:  {model.n_quantum_params()}")

    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = nn.CrossEntropyLoss()

    best = 0.0
    os.makedirs("checkpoints", exist_ok=True)
    for epoch in range(1, epochs + 1):
        model.train()
        run = 0.0
        for img, qid, ans in train_dl:
            logits = model(img, qid)
            loss = loss_fn(logits, ans)
            opt.zero_grad()
            loss.backward()
            opt.step()
            run += loss.item()
        val_acc = evaluate(model, val_dl, device)
        print(f"epoch {epoch:2d}  loss={run/len(train_dl):.4f}  val_acc={val_acc:.3f}")
        if val_acc > best:
            best = val_acc
            torch.save(model.state_dict(), CKPT)
    print(f"Best val_acc = {best:.3f}  saved -> {CKPT}\n")
    model.load_state_dict(torch.load(CKPT, map_location="cpu"))
    return model


def save_sample_png(img_tensor: torch.Tensor, path: str) -> None:
    """img_tensor is in [-1, 1]. Save as PNG."""
    arr = ((img_tensor.clamp(-1, 1) + 1) * 127.5).byte()
    arr = arr.permute(1, 2, 0).cpu().numpy()
    Image.fromarray(arr).save(path)


@torch.no_grad()
def ask_all_questions(model: QuantumVQA, n_samples: int = 4) -> None:
    os.makedirs(SAMPLES_DIR, exist_ok=True)
    ds = SyntheticVQADataset(size=n_samples, seed=999)
    print("=" * 60)
    print("INFERENCE — asking three forensic questions per image")
    print("=" * 60)
    correct = 0
    total = 0
    for i in range(n_samples):
        img, _, _ = ds[i]
        save_sample_png(img, os.path.join(SAMPLES_DIR, f"sample_{i}.png"))
        gt = [ds.auth[i], ds.manip[i], ds.loc[i]]
        gt_str = (f"auth={decode_answer(0, gt[0])}, "
                  f"manip={decode_answer(1, gt[1])}, "
                  f"loc={decode_answer(2, gt[2])}")
        print(f"\nSample {i}  ->  samples/sample_{i}.png")
        print(f"  ground truth: {gt_str}")
        img_b = img.unsqueeze(0)
        for qid, q_text in enumerate(QUESTIONS):
            logits = model(img_b, torch.tensor([qid]))
            n_valid = 2 if qid == 0 else 4
            probs = torch.softmax(logits[0, :n_valid], dim=-1)
            pred_idx = int(probs.argmax().item())
            ans = decode_answer(qid, pred_idx)
            tag = "OK" if pred_idx == gt[qid] else "WRONG"
            total += 1
            if pred_idx == gt[qid]:
                correct += 1
            print(f"  Q: {q_text}")
            print(f"  A: {ans}  (conf={probs[pred_idx].item():.2f}) [{tag}]")
    print(f"\nDemo accuracy: {correct}/{total} = {correct/total:.1%}")
    print(f"Sample images saved to ./{SAMPLES_DIR}/")


def main():
    epochs = 10
    if "--epochs" in sys.argv:
        epochs = int(sys.argv[sys.argv.index("--epochs") + 1])
    print(f"Quantum-VQA demo: training for {epochs} epoch(s) on CPU\n")
    model = train_quick(epochs=epochs)
    ask_all_questions(model, n_samples=4)


if __name__ == "__main__":
    main()
