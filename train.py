"""
Train the Quantum-VQA model on the synthetic forensic-VQA dataset.

Usage:
    python train.py --epochs 5 --batch-size 32

Outputs:
    checkpoints/qvqa.pt
"""
from __future__ import annotations

import argparse
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import SyntheticVQADataset, QUESTIONS
from model import QuantumVQA


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--train-size", type=int, default=1500)
    p.add_argument("--val-size", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=str, default="checkpoints/qvqa.pt")
    return p.parse_args()


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for img, qid, ans in loader:
            img, qid, ans = img.to(device), qid.to(device), ans.to(device)
            logits = model(img, qid)
            pred = logits.argmax(dim=-1)
            correct += (pred == ans).sum().item()
            total += ans.size(0)
    return correct / max(total, 1)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cpu")  # quantum sim is CPU-only by default
    print(f"Device: {device}")

    train_ds = SyntheticVQADataset(size=args.train_size, seed=args.seed)
    val_ds = SyntheticVQADataset(size=args.val_size, seed=args.seed + 1)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size)

    model = QuantumVQA(n_questions=len(QUESTIONS), n_answer_classes=4).to(device)
    print(f"Total params:    {sum(p.numel() for p in model.parameters()):,}")
    print(f"Quantum params:  {model.n_quantum_params():,}")

    optim = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, T_max=args.epochs, eta_min=args.lr * 0.01
    )
    loss_fn = nn.CrossEntropyLoss()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    best = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running = 0.0
        for step, (img, qid, ans) in enumerate(train_dl, 1):
            img, qid, ans = img.to(device), qid.to(device), ans.to(device)
            logits = model(img, qid)
            loss = loss_fn(logits, ans)
            optim.zero_grad()
            loss.backward()
            optim.step()
            running += loss.item()
            if step % 10 == 0:
                print(f"epoch {epoch} step {step}/{len(train_dl)} "
                      f"loss={running/step:.4f}")
        val_acc = evaluate(model, val_dl, device)
        scheduler.step()
        dt = time.time() - t0
        print(f"[epoch {epoch}] train_loss={running/len(train_dl):.4f} "
              f"val_acc={val_acc:.3f}  lr={optim.param_groups[0]['lr']:.5f}  "
              f"time={dt:.1f}s")
        if val_acc > best:
            best = val_acc
            torch.save(model.state_dict(), args.out)
            print(f"  -> saved best to {args.out} (val_acc={val_acc:.3f})")

    print(f"\nDone. Best val_acc = {best:.3f}. Checkpoint: {args.out}")


if __name__ == "__main__":
    main()
