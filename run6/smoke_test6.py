#!/usr/bin/env python3
"""TS1 run-6 CPU smoke tests for train6.py (P2 + copy-paste).

CPU ONLY — no CUDA, no Kaggle. Run from ~/workspace/restaurant-ai:
    .venv/bin/python run6/smoke_test6.py

Tests:
  (a) forward @512 — per-level shapes + param count (train6 vs train)
  (b) one training step on real labeled frames — loss finite
  (c) 20-step mini-run (copy-paste ON) — loss finite throughout, no NaN
  (d) P2 assignment check — a ~16px distant table gets P2 positives
  (e) copy-paste OFF == run-5 dataset output (same seed, same item)
"""
import json
import math
import os
import random
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import train as train5
import train6

FRAMES_DIR = os.path.join(ROOT, "run5/teacher-frames-flat")
LABELS_JSON = os.path.join(ROOT, "run5/labels/labels_clean_filtered.json")

torch.set_num_threads(4)
DEVICE = torch.device("cpu")


def build_small_index(n=40):
    """Small index from the run-5 teacher labels (real frames + boxes)."""
    with open(LABELS_JSON) as f:
        coco = json.load(f)
    boxes_by_image = {}
    for ann in coco["annotations"]:
        cls = train6.COCO_CAT_TO_CLASS.get(ann["category_id"])
        if cls is None or ann.get("iscrowd", 0):
            continue
        x, y, w, h = ann["bbox"]
        if w < 2 or h < 2:
            continue
        boxes_by_image.setdefault(ann["image_id"], []).append(
            ([x, y, x + w, y + h], cls))
    index = []
    for img in coco["images"]:
        items = boxes_by_image.get(img["id"])
        if not items:
            continue
        path = os.path.join(FRAMES_DIR, img["file_name"])
        if not os.path.exists(path):
            continue
        boxes, labels = zip(*items)
        index.append({"file": path, "width": img["width"],
                      "height": img["height"],
                      "boxes": [list(map(float, b)) for b in boxes],
                      "labels": list(labels)})
        if len(index) >= n:
            break
    return index


def test_forward_shapes():
    print("=== (a) forward @512: shapes + params ===")
    for name, mod in (("train.py (run 5)", train5),
                      ("train6.py (run 6)", train6)):
        m = mod.TableDetector(num_classes=3, fpn_width=128)
        m.eval()
        n = sum(p.numel() for p in m.parameters())
        with torch.no_grad():
            cls_out, reg_out, ctr_out = m(torch.rand(1, 3, 512, 512))
        print(f"  {name}: params {n:,} ({n / 1e6:.3f}M), "
              f"levels {len(cls_out)}")
        for lvl, (c, r, t) in enumerate(zip(cls_out, reg_out, ctr_out)):
            print(f"    L{lvl} stride {m.STRIDES[lvl]}: cls {tuple(c.shape)} "
                  f"reg {tuple(r.shape)} ctr {tuple(t.shape)}")
        nloc = sum(c.shape[2] * c.shape[3] for c in cls_out)
        print(f"    total locations/image: {nloc:,}")
    m6 = train6.TableDetector(num_classes=3, fpn_width=128)
    assert m6.STRIDES == (4, 8, 16, 32)
    assert m6.REG_RANGES == ((0, 32), (32, 64), (64, 128), (128, 10000))
    assert len(m6.head.scales) == 4
    print("  [PASS] strides/ranges/scales are 4-level")


def test_p2_assignment():
    print("=== (d) P2 assignment: ~16px distant table ===")
    # A 16x13 px table at 512 input, centred at (200, 150).
    gt = torch.tensor([[192.0, 143.5, 208.0, 156.5]])
    lab = torch.tensor([2])
    for lvl, (stride, rr) in enumerate(zip(train6.TableDetector.STRIDES,
                                           train6.TableDetector.REG_RANGES)):
        h = w = 512 // stride
        locs = train6.level_locations(h, w, stride, DEVICE)
        _, _, _, pos = train6.compute_targets(locs, gt, lab, rr, 3)
        print(f"  L{lvl} stride {stride} range {rr}: "
              f"{int(pos.sum())} positive locations")
    # Expect: P2 gets positives, P3+ get none for this tiny box.
    locs2 = train6.level_locations(128, 128, 4, DEVICE)
    _, _, _, pos2 = train6.compute_targets(
        locs2, gt, lab, train6.TableDetector.REG_RANGES[0], 3)
    assert int(pos2.sum()) > 0, "P2 got ZERO positives for a 16px table!"
    locs3 = train6.level_locations(64, 64, 8, DEVICE)
    _, _, _, pos3 = train6.compute_targets(
        locs3, gt, lab, train6.TableDetector.REG_RANGES[1], 3)
    assert int(pos3.sum()) == 0, "P3 wrongly claimed the 16px table"
    print("  [PASS] 16px table -> P2 only (run 5: P3 only, ~2 cells)")


def test_copy_paste_off_matches_run5():
    print("=== (e) copy-paste OFF == run-5 dataset output ===")
    index = build_small_index(4)
    random.seed(123)
    torch.manual_seed(123)
    ds5 = train5.CocoDetDataset(index, 512, augment=True)
    img5, tgt5 = ds5[0]
    random.seed(123)
    torch.manual_seed(123)
    ds6 = train6.CocoDetDataset(index, 512, augment=True, copy_paste=False)
    img6, tgt6 = ds6[0]
    same_img = torch.equal(img5, img6)
    same_boxes = torch.equal(tgt5["boxes"], tgt6["boxes"])
    same_labels = torch.equal(tgt5["labels"], tgt6["labels"])
    print(f"  image identical: {same_img}, boxes identical: {same_boxes}, "
          f"labels identical: {same_labels}")
    assert same_img and same_boxes and same_labels
    print("  [PASS] copy-paste OFF reproduces run-5 behaviour exactly")


def one_step(model, images, targets, optimizer):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    cls_out, reg_out, ctr_out = model(images)
    loss, l_cls, l_reg, l_ctr = train6.fcos_loss(
        cls_out, reg_out, ctr_out, targets, model, 512)
    assert torch.isfinite(loss), f"non-finite loss: {loss}"
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return (float(loss.detach()), float(l_cls.detach()),
            float(l_reg.detach()), float(l_ctr.detach()))


def test_training_steps():
    print("=== (b)+(c) training steps on real frames (copy-paste ON) ===")
    index = build_small_index(40)
    ds = train6.CocoDetDataset(index, 512, augment=True, copy_paste=True)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=2, shuffle=True, num_workers=0,
        collate_fn=train6.collate, drop_last=True)
    torch.manual_seed(42)
    model = train6.TableDetector(num_classes=3, fpn_width=128)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4,
                            weight_decay=1e-4)
    it = iter(loader)
    images, targets = next(it)
    n_boxes = sum(len(t["boxes"]) for t in targets)
    loss, lc, lr_, lct = one_step(model, images, targets, opt)
    print(f"  step 1: loss {loss:.4f} (cls {lc:.4f} reg {lr_:.4f} "
          f"ctr {lct:.4f}), boxes in batch: {n_boxes}")
    assert math.isfinite(loss)
    print("  [PASS] (b) one training step — loss finite")
    losses = [loss]
    for step in range(2, 21):
        try:
            images, targets = next(it)
        except StopIteration:
            it = iter(loader)
            images, targets = next(it)
        loss, _, _, _ = one_step(model, images, targets, opt)
        assert math.isfinite(loss), f"NaN at step {step}"
        losses.append(loss)
        if step % 5 == 0:
            print(f"  step {step}: loss {loss:.4f}")
    print(f"  20 steps: first {losses[0]:.4f} -> last {losses[-1]:.4f}, "
          f"min {min(losses):.4f}, max {max(losses):.4f}, no NaN")
    print("  [PASS] (c) 20-step mini-run — finite throughout")


if __name__ == "__main__":
    test_forward_shapes()
    test_p2_assignment()
    test_copy_paste_off_matches_run5()
    test_training_steps()
    print("\nALL SMOKE TESTS PASSED")
