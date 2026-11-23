#!/usr/bin/env python3
"""Analytic parameter count for TableDetector (no torch needed).

Mirrors the layer definitions in train.py exactly:
- Conv2d params = out * in * k * k (+ out if bias)
- DW conv (groups=cin): cin * 9, no bias
- BatchNorm2d: 2 * channels (weight + bias)
- GroupNorm: 2 * channels
- Per-level reg scales: 1 param each
"""
import sys

sys.path.insert(0, ".")
# Import ONLY the stage config (train.py imports torch at top level, so we
# parse the BACKBONE_STAGES literal out of the file instead of importing).
import ast

with open("train.py") as f:
    tree = ast.parse(f.read())

stages = None
for node in tree.body:
    if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "BACKBONE_STAGES":
        stages = ast.literal_eval(node.value)
assert stages, "BACKBONE_STAGES not found in train.py"

FPN_WIDTH = 128
NUM_CLASSES = 3
NUM_LEVELS = 3
NUM_CONVS = 4  # tower convs per tower (see DetectionHead in train.py)


def conv(cin, cout, k, bias):
    return cin * cout * k * k + (cout if bias else 0)


def bn(c):
    return 2 * c


def gn(c):
    return 2 * c


total = 0
detail = {}

# Stem: Conv 3->32 k3 s2 (no bias) + BN
stem = conv(3, 32, 3, False) + bn(32)
detail["stem"] = stem
total += stem

# Backbone stages
cin = 32
bb = 0
for cout, stride, repeats in stages:
    for r in range(repeats):
        # DW 3x3 (groups=cin, no bias) + BN + PW 1x1 (no bias) + BN
        blk = cin * 9 + bn(cin) + cin * cout + bn(cout)
        bb += blk
        cin = cout
detail["backbone_dwsep"] = bb
total += bb

# FPN: laterals 1x1 (bias) + outputs 3x3 (bias), from C3/C4/C5 = 256/512/1024
fpn = 0
for c in (256, 512, 1024):
    fpn += conv(c, FPN_WIDTH, 1, True)
for _ in range(3):
    fpn += conv(FPN_WIDTH, FPN_WIDTH, 3, True)
detail["fpn"] = fpn
total += fpn

# Head: 2 towers x NUM_CONVS x (3x3 conv bias + GN), + 3 pred convs + scales
tower_conv = conv(FPN_WIDTH, FPN_WIDTH, 3, True) + gn(FPN_WIDTH)
towers = 2 * NUM_CONVS * tower_conv
preds = (conv(FPN_WIDTH, NUM_CLASSES, 3, True)
         + conv(FPN_WIDTH, 4, 3, True)
         + conv(FPN_WIDTH, 1, 3, True))
scales = NUM_LEVELS
detail["head_towers"] = towers
detail["head_preds"] = preds
detail["head_scales"] = scales
total += towers + preds + scales

print("Backbone stages (from train.py):", stages)
for k, v in detail.items():
    print(f"  {k:18s} {v:>10,} params")
print(f"  {'TOTAL':18s} {total:>10,} params  ({total / 1e6:.2f}M)")
print(f"  backbone total     {stem + bb:>10,} params  ({(stem + bb) / 1e6:.2f}M)")
print(f"  head+fpn total     {fpn + towers + preds + scales:>10,} params  ({(fpn + towers + preds + scales) / 1e6:.2f}M)")
assert 5_000_000 <= total <= 6_000_000, "TOTAL OUT OF 5-6M TARGET RANGE"
print("OK: total is within the 5-6M target range.")
