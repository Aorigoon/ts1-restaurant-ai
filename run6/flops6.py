#!/usr/bin/env python3
"""Measure forward MACs (multiply-adds) of train.py vs train6.py @512.

Hook-based counter: registers a forward hook on every Conv2d and sums
(cin * kh * kw * cout * out_h * out_w). No timing involved, so CPU
contention cannot skew it. Run from ~/workspace/restaurant-ai:
    .venv/bin/python run6/flops6.py
"""
import sys

import torch
import torch.nn as nn

sys.path.insert(0, "/home/hatch/workspace/restaurant-ai")

import train as train5
import train6


def count_macs(model):
    total = [0]
    per_part = {"backbone": [0], "fpn": [0], "head": [0]}

    def hook(module, inp, out, part):
        _, _, oh, ow = out.shape
        macs = (module.in_channels * module.kernel_size[0]
                * module.kernel_size[1] * module.out_channels * oh * ow)
        # Depthwise convs: groups == in_channels == out_channels.
        if module.groups == module.in_channels and module.groups > 1:
            macs = (module.in_channels * module.kernel_size[0]
                    * module.kernel_size[1] * oh * ow)
        total[0] += macs
        per_part[part][0] += macs

    handles = []
    for name, m in model.named_modules():
        if isinstance(m, nn.Conv2d):
            part = ("backbone" if name.startswith("backbone")
                    else "fpn" if name.startswith("fpn") else "head")
            handles.append(m.register_forward_hook(
                lambda mod, i, o, p=part: hook(mod, i, o, p)))
    with torch.no_grad():
        model(torch.rand(1, 3, 512, 512))
    for h in handles:
        h.remove()
    return total[0], {k: v[0] for k, v in per_part.items()}


def main():
    results = {}
    for name, mod in (("train.py (run 5)", train5),
                      ("train6.py (run 6)", train6)):
        torch.manual_seed(42)
        m = mod.TableDetector(num_classes=3, fpn_width=128)
        m.eval()
        total, parts = count_macs(m)
        results[name] = total
        print(f"[{name}] forward MACs @512: {total / 1e9:.2f} GMACs "
              f"({total / 1e9 * 2:.2f} GFLOPs)")
        for p, v in parts.items():
            print(f"    {p}: {v / 1e9:.2f} GMACs ({100 * v / total:.0f}%)")
    names = list(results)
    print(f"[ratio] train6 / train = "
          f"{results[names[1]] / results[names[0]]:.2f}x")


if __name__ == "__main__":
    main()
