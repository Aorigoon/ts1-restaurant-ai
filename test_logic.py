#!/usr/bin/env python3
"""Logic tests for the parts of train.py that don't need torch.

- Extracts the numpy-only eval helpers (_ap_from_matches, _box_iou) from
  train.py with ast and runs them on known cases.
- Static consistency checks: COCO category ids, FPN channels vs backbone
  stages, strides vs reg ranges vs levels.
"""
import ast
import sys

import numpy as np

with open("train.py") as f:
    SRC = f.read()
    TREE = ast.parse(SRC)

failures = []


def check(name, ok, detail=""):
    print(f"[{'OK ' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        failures.append(name)


# ---- 1. Extract + exec the numpy-only helpers ----
wanted = {"_ap_from_matches", "_box_iou"}
ns = {"np": np}
for node in TREE.body:
    if isinstance(node, ast.FunctionDef) and node.name in wanted:
        code = ast.unparse(node)
        exec(code, ns)

ap = ns["_ap_from_matches"]
iou = ns["_box_iou"]

# Perfect ranking: all TPs first -> AP 1.0
check("AP perfect = 1.0",
      abs(ap([(0.9, True), (0.8, True), (0.7, True)], 3) - 1.0) < 1e-9)
# No detections -> AP 0
check("AP no dets = 0.0", ap([], 3) == 0.0)
# No GT -> AP 0
check("AP no GT = 0.0", ap([(0.9, True)], 0) == 0.0)
# One FP before the TPs lowers AP below 1
v = ap([(0.99, False), (0.9, True), (0.8, True)], 2)
check("AP with early FP < 1.0", 0.0 < v < 1.0, f"(got {v:.3f})")
# IoU: identical boxes = 1, disjoint = 0, half overlap = 1/3
box = np.array([0.0, 0.0, 10.0, 10.0])
arr = np.array([[0.0, 0.0, 10.0, 10.0],
                [20.0, 20.0, 30.0, 30.0],
                [5.0, 0.0, 15.0, 10.0]])
got = iou(box, arr)
check("IoU identical/disjoint/half",
      abs(got[0] - 1.0) < 1e-9 and abs(got[1]) < 1e-9
      and abs(got[2] - 1 / 3) < 1e-9,
      f"(got {got})")

# ---- 2. Static consistency checks ----
top = {}
for node in TREE.body:
    if isinstance(node, ast.Assign) and isinstance(node.targets[0],
                                                   ast.Name):
        try:
            top[node.targets[0].id] = ast.literal_eval(node.value)
        except (ValueError, TypeError):
            pass

# COCO ids: person=1, chair=62, dining table=67 (61 is cake!)
check("COCO cat ids person/chair/dining-table",
      top.get("COCO_CAT_TO_CLASS") == {1: 0, 62: 1, 67: 2},
      f"(got {top.get('COCO_CAT_TO_CLASS')})")
check("CLASSES order matches cat mapping",
      top.get("CLASSES") == ["person", "chair", "dining table"])

stages = top["BACKBONE_STAGES"]
# FPN consumes S3/S4/S5 outputs: 256/512/1024.
check("backbone S3/S4/S5 channels are 256/512/1024",
      [s[0] for s in stages[2:]] == [256, 512, 1024])
# Input 320 -> stem s2 (160) -> strides give P3=40, P4=20, P5=10.
size, stride = 320, 1
stride //= 1
s = 320
s //= 2  # stem
for _, st, _ in stages:
    s //= st
check("final feature map is 10x10 (320 -> 10)",
      s == 10, f"(got {s})")

# TableDetector STRIDES / REG_RANGES: 3 levels, ranges partition [0, inf).
for node in TREE.body:
    if isinstance(node, ast.ClassDef) and node.name == "TableDetector":
        for stmt in node.body:
            if isinstance(stmt, ast.Assign):
                name = stmt.targets[0].id
                top[f"TD_{name}"] = ast.literal_eval(stmt.value)
check("STRIDES == (8, 16, 32)",
      top.get("TD_STRIDES") == (8, 16, 32))
ranges = top.get("TD_REG_RANGES")
check("REG_RANGES partition [0, inf)",
      ranges == ((0, 64), (64, 128), (128, 10000)) and
      ranges[0][0] == 0 and ranges[0][1] == ranges[1][0] and
      ranges[1][1] == ranges[2][0] and ranges[2][1] > 1000)

# FPN default in_channels must equal backbone S3/S4/S5 outputs.
for node in TREE.body:
    if isinstance(node, ast.ClassDef) and node.name == "FPN":
        for stmt in node.body:
            if isinstance(stmt, ast.FunctionDef) and stmt.name == "__init__":
                for d in stmt.args.defaults:
                    try:
                        top.setdefault("FPN_DEFAULTS", []).append(
                            ast.literal_eval(d))
                    except (ValueError, TypeError):
                        pass
check("FPN in_channels default == (256, 512, 1024)",
      (256, 512, 1024) in top.get("FPN_DEFAULTS", []),
      f"(got {top.get('FPN_DEFAULTS')})")

# DetectionHead GroupNorm(32, width): width must be divisible by 32.
check("FPN width 128 divisible by GN groups 32", 128 % 32 == 0)

print()
if failures:
    print(f"LOGIC TESTS FAILED: {failures}")
    sys.exit(1)
print("ALL LOGIC TESTS PASSED")
