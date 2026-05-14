"""
Synthetic VQA dataset for forensic-style questions.

We generate 64x64 RGB images on the fly. Each sample has a hidden
(label_authenticity, label_manipulation, label_location) tuple. We then expose
three question templates the model must answer:

    Q0: "Is this image real or fake?"            -> 2 classes
    Q1: "What manipulation type is present?"     -> 4 classes
    Q2: "Where is the artifact located?"         -> 4 classes

For simplicity, every head produces 4 logits (the binary head uses only the
first 2 indices).

The dataset is fully synthetic so the repo runs anywhere with no downloads.
"""
from __future__ import annotations

import torch
from torch.utils.data import Dataset


MANIP_NAMES = ["none", "blur", "noise", "edge"]
LOC_NAMES = ["none", "top", "bottom", "center"]
AUTH_NAMES = ["real", "fake"]

QUESTIONS = [
    "Is this image real or fake?",
    "What manipulation type is present?",
    "Where is the artifact located?",
]


def _draw_base(rng: torch.Generator) -> torch.Tensor:
    """Random smooth-ish 64x64 RGB tensor in [0, 1]."""
    low = torch.rand(3, 8, 8, generator=rng)
    img = torch.nn.functional.interpolate(
        low.unsqueeze(0), size=(64, 64), mode="bilinear", align_corners=False
    ).squeeze(0)
    return img.clamp(0, 1)


def _apply_manipulation(img: torch.Tensor, manip: int, loc: int,
                        rng: torch.Generator) -> torch.Tensor:
    """Apply manipulation `manip` to a region selected by `loc`."""
    if manip == 0:  # none
        return img

    out = img.clone()
    # Region masks
    if loc == 1:    # top
        sl = (slice(None), slice(0, 32), slice(None))
    elif loc == 2:  # bottom
        sl = (slice(None), slice(32, 64), slice(None))
    elif loc == 3:  # center
        sl = (slice(None), slice(16, 48), slice(16, 48))
    else:           # 'none' location but a manipulation was requested:
        sl = (slice(None), slice(None), slice(None))

    region = out[sl]
    if manip == 1:    # blur (downsample-upsample)
        small = torch.nn.functional.avg_pool2d(region.unsqueeze(0), 4).squeeze(0)
        region = torch.nn.functional.interpolate(
            small.unsqueeze(0), size=region.shape[-2:], mode="bilinear",
            align_corners=False,
        ).squeeze(0)
    elif manip == 2:  # noise
        region = region + 0.25 * torch.randn(region.shape, generator=rng)
    elif manip == 3:  # edge (vertical gradient)
        h, w = region.shape[-2:]
        grad = torch.linspace(-0.3, 0.3, w).view(1, 1, w).expand(3, h, w)
        region = region + grad
    out[sl] = region.clamp(0, 1)
    return out


class SyntheticVQADataset(Dataset):
    """Each item = (image, question_id, answer_label)."""

    def __init__(self, size: int = 2000, seed: int = 0):
        self.size = size
        # Build deterministic labels and seeds for reproducibility
        self.rng_master = torch.Generator().manual_seed(seed)
        n_q = len(QUESTIONS)

        # Pre-generate the latent labels for `size` images
        self.auth = []
        self.manip = []
        self.loc = []
        self.img_seeds = torch.randint(
            0, 2**31 - 1, (size,), generator=self.rng_master
        ).tolist()
        for _ in range(size):
            real = torch.rand(1, generator=self.rng_master).item() < 0.5
            if real:
                self.auth.append(0)        # real
                self.manip.append(0)       # none
                self.loc.append(0)         # none
            else:
                self.auth.append(1)        # fake
                self.manip.append(
                    1 + int(torch.randint(0, 3, (1,), generator=self.rng_master).item())
                )
                self.loc.append(
                    1 + int(torch.randint(0, 3, (1,), generator=self.rng_master).item())
                )
        # For training: cycle through the 3 question types
        self.q_ids = [i % n_q for i in range(size)]

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int):
        rng = torch.Generator().manual_seed(self.img_seeds[idx])
        img = _draw_base(rng)
        img = _apply_manipulation(img, self.manip[idx], self.loc[idx], rng)
        # Normalize to [-1, 1] for the CNN
        img = img * 2 - 1

        q_id = self.q_ids[idx]
        if q_id == 0:
            ans = self.auth[idx]
        elif q_id == 1:
            ans = self.manip[idx]
        else:
            ans = self.loc[idx]
        return img.float(), int(q_id), int(ans)


def decode_answer(question_id: int, label_idx: int) -> str:
    if question_id == 0:
        return AUTH_NAMES[label_idx] if label_idx < len(AUTH_NAMES) else "?"
    if question_id == 1:
        return MANIP_NAMES[label_idx]
    if question_id == 2:
        return LOC_NAMES[label_idx]
    return "?"
