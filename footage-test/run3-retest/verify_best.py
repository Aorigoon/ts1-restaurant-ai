#!/usr/bin/env python3
"""Run-3 retest step 2: verify checkpoints-gpu/best.pt loads, has the
right param count, and runs one CPU forward pass. Prints checkpoint
metadata (epoch, best_map) — no training, no writes to the checkpoint."""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from train import CFG, CLASSES, TableDetector  # noqa: E402

CKPT = os.path.join(ROOT, "kaggle-run3-gpu/checkpoints-gpu/best.pt")


def main():
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    print(f"[ckpt] keys: {sorted(ckpt.keys())}")
    print(f"[ckpt] epoch: {ckpt.get('epoch')}, "
          f"best val mAP@0.5: {ckpt.get('best_map')}")
    model = TableDetector(num_classes=len(CLASSES),
                          fpn_width=CFG["fpn_width"])
    model.load_state_dict(ckpt["model_state"])  # strict
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] params: {n_params:,}")
    assert n_params == 5227211, f"param mismatch: {n_params}"
    model.eval()
    with torch.no_grad():
        x = torch.rand(1, 3, CFG["img_size"], CFG["img_size"])
        outs = model(x)
    n_out = sum(len(g) for g in outs)
    print(f"[forward] OK — {len(outs)} groups, {n_out} tensors, "
          f"shapes: {[tuple(o.shape) for g in outs for o in g]}")
    print("[verify] PASS")


if __name__ == "__main__":
    main()
