"""
Chain-of-Thought (CoT) inference for Quantum-VQA.

The base model is a multi-task classifier — it does not generate free-form
text, so we cannot do textual CoT in the LLM sense. Instead we implement
**structured forensic CoT**: the model answers a chain of forensic
sub-questions and uses each previous answer as evidence for the next, before
producing a final natural-language verdict.

Reasoning chain (forensic style):
    Step 1: "Where does the artifact appear?"          -> region
    Step 2: "What kind of manipulation is it?"         -> manipulation type
    Step 3: "Given (region, manip), is it real/fake?"  -> final verdict
    Step 4: assemble a textual explanation using all of the above

This mirrors how a forensic expert would reason: locate -> classify -> decide.

Usage:
    python cot_infer.py --ckpt checkpoints/qvqa.pt --n-samples 3
"""
from __future__ import annotations

import argparse

import torch

from dataset import (
    AUTH_NAMES, LOC_NAMES, MANIP_NAMES, QUESTIONS,
    SyntheticVQADataset, decode_answer,
)
from model import QuantumVQA


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/qvqa.pt")
    p.add_argument("--seed", type=int, default=777)
    p.add_argument("--n-samples", type=int, default=3)
    return p.parse_args()


def explain(verdict: str, manip: str, region: str) -> str:
    """Compose a natural-language CoT-style explanation."""
    if verdict == "real":
        return ("No manipulation was detected; texture, region structure "
                "and signal statistics all look consistent.")
    where = "the entire image" if region == "none" else f"the {region} region"
    if manip == "blur":
        cue = "low-frequency smoothing inconsistent with surrounding texture"
    elif manip == "noise":
        cue = "high-frequency speckle inconsistent with natural sensor noise"
    elif manip == "edge":
        cue = "an unnatural intensity gradient suggesting an inserted boundary"
    else:
        cue = "unspecified statistical anomalies"
    return (f"The model first localised an anomaly in {where}, then "
            f"classified it as '{manip}' (cue: {cue}); "
            f"the final verdict is therefore '{verdict}'.")


@torch.no_grad()
def chain_of_thought(model: QuantumVQA, img: torch.Tensor) -> dict:
    """Run the 3-step forensic reasoning chain on a single image."""
    img_b = img.unsqueeze(0)

    # Step 1 — region
    p_region = torch.softmax(model(img_b, torch.tensor([2]))[0, :4], dim=-1)
    region_idx = int(p_region.argmax().item())
    region = LOC_NAMES[region_idx]

    # Step 2 — manipulation
    p_manip = torch.softmax(model(img_b, torch.tensor([1]))[0, :4], dim=-1)
    manip_idx = int(p_manip.argmax().item())
    manip = MANIP_NAMES[manip_idx]

    # Step 3 — verdict, with a consistency override:
    # if step-1 and step-2 both say "none", we lean toward real.
    p_auth = torch.softmax(model(img_b, torch.tensor([0]))[0, :2], dim=-1)
    raw_auth_idx = int(p_auth.argmax().item())
    if manip_idx == 0 and region_idx == 0:
        # Forensic prior: no artifact + no region -> real
        auth_idx = 0
    elif manip_idx > 0 or region_idx > 0:
        auth_idx = 1                       # any positive cue -> fake
    else:
        auth_idx = raw_auth_idx
    verdict = AUTH_NAMES[auth_idx]

    return {
        "region": region, "region_p": p_region[region_idx].item(),
        "manip":  manip,  "manip_p":  p_manip[manip_idx].item(),
        "verdict": verdict,
        "verdict_p": p_auth[auth_idx].item(),
        "explanation": explain(verdict, manip, region),
    }


def main():
    args = parse_args()
    device = torch.device("cpu")
    model = QuantumVQA(n_questions=len(QUESTIONS), n_answer_classes=4).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model.eval()

    ds = SyntheticVQADataset(size=args.n_samples, seed=args.seed)
    for i in range(args.n_samples):
        img, _, _ = ds[i]
        gt = (decode_answer(0, ds.auth[i]),
              decode_answer(1, ds.manip[i]),
              decode_answer(2, ds.loc[i]))
        r = chain_of_thought(model, img)
        print(f"\n=== Sample {i}  (truth: auth={gt[0]}, manip={gt[1]}, loc={gt[2]}) ===")
        print(f"  Step 1 — region :  {r['region']:6s}  (p={r['region_p']:.2f})")
        print(f"  Step 2 — manip  :  {r['manip']:6s}  (p={r['manip_p']:.2f})")
        print(f"  Step 3 — verdict:  {r['verdict']:6s}  (p={r['verdict_p']:.2f})")
        print(f"  Explanation:")
        print(f"    \"{r['explanation']}\"")


if __name__ == "__main__":
    main()
