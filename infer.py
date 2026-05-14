"""
Interactive Quantum-VQA inference: ask multiple questions about a single image.

Usage:
    python infer.py --ckpt checkpoints/qvqa.pt
"""
from __future__ import annotations

import argparse

import torch

from dataset import QUESTIONS, SyntheticVQADataset, decode_answer
from model import QuantumVQA


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/qvqa.pt")
    p.add_argument("--seed", type=int, default=123,
                   help="seed for the synthetic sample we ask questions about")
    p.add_argument("--n-samples", type=int, default=3)
    return p.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    device = torch.device("cpu")

    model = QuantumVQA(n_questions=len(QUESTIONS), n_answer_classes=4).to(device)
    state = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(state)
    model.eval()

    # Draw a few samples and ask all three questions about each
    ds = SyntheticVQADataset(size=args.n_samples, seed=args.seed)
    for i in range(args.n_samples):
        img, _, _ = ds[i]                              # we'll re-ask all Qs
        gt_auth = ds.auth[i]
        gt_manip = ds.manip[i]
        gt_loc = ds.loc[i]
        gt = [gt_auth, gt_manip, gt_loc]

        print(f"\n=== Sample {i} (ground truth: auth={decode_answer(0, gt_auth)}, "
              f"manip={decode_answer(1, gt_manip)}, "
              f"loc={decode_answer(2, gt_loc)}) ===")
        img_b = img.unsqueeze(0).to(device)
        for qid, q_text in enumerate(QUESTIONS):
            logits = model(img_b, torch.tensor([qid], device=device))
            n_valid = 2 if qid == 0 else 4
            probs = torch.softmax(logits[0, :n_valid], dim=-1)
            pred_idx = int(probs.argmax().item())
            ans = decode_answer(qid, pred_idx)
            correct = "OK" if pred_idx == gt[qid] else "WRONG"
            print(f"  Q: {q_text}")
            print(f"  A: {ans}  (conf={probs[pred_idx].item():.2f})  [{correct}]")


if __name__ == "__main__":
    main()
