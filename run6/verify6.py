#!/usr/bin/env python3
"""Run-6 verification part 2 (CPU only):
  (f) decode_detections + NMS end-to-end with 4 levels (train6)
  (g) run6_retest.py imports cleanly; filter_mega_tables unit test;
      both detect() patches applied.
"""
import sys

import numpy as np
import torch

ROOT = "/home/hatch/workspace/restaurant-ai"
sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + "/footage-test")
sys.path.insert(0, ROOT + "/footage-test/live-restaurant")
sys.path.insert(0, ROOT + "/footage-test/run6-retest")

import train6


def test_decode():
    print("=== (f) decode + NMS with 4 levels ===")
    torch.manual_seed(42)
    model = train6.TableDetector(num_classes=3, fpn_width=128)
    model.eval()
    cfg = dict(train6.CFG)
    cfg["img_size"] = 512
    with torch.no_grad():
        cls_out, reg_out, ctr_out = model(torch.rand(2, 3, 512, 512))
        dets = train6.decode_detections(cls_out, reg_out, ctr_out,
                                        model, cfg)
    assert len(dets) == 2
    for i, d in enumerate(dets):
        n = len(d["boxes"])
        assert d["scores"].shape == (n,) and d["labels"].shape == (n,)
        assert d["boxes"].shape == (n, 4)
        print(f"  image {i}: {n} detections after NMS "
              f"(max {cfg['max_detections']})")
    print("  [PASS] decode + batched_nms run cleanly over 4 levels")


def test_retest():
    print("=== (g) run6_retest.py import + filter unit test ===")
    import footage_test
    import live_restaurant_test as live_test
    import run6_retest as r6
    assert r6.RUN6_PARAMS == 5391308, r6.RUN6_PARAMS
    assert r6.TABLE_MAX_FRAME_FRAC == 0.25
    # Both detect() names patched to the filtered wrapper.
    assert footage_test.detect is r6._filtered_detect
    assert live_test.detect is r6._filtered_detect
    assert footage_test.TableDetector is train6.TableDetector
    print("  [PASS] imports OK; detect patched in footage_test + "
          "live_restaurant_test; TableDetector is train6's")

    # Filter unit test: 512x512 frame (area 262144). A table box
    # 300x300 = 90000 px = 34% -> dropped. A 200x200 = 15% -> kept.
    # A 300x300 PERSON box -> kept (filter is tables-only).
    boxes = np.array([[10, 10, 310, 310],     # table 34% -> DROP
                      [10, 10, 210, 210],     # table 15% -> keep
                      [300, 300, 500, 500],   # table 15% -> keep
                      [0, 0, 300, 300]],      # person 34% -> keep
                     dtype=np.float32)
    scores = np.array([0.9, 0.8, 0.7, 0.95], dtype=np.float32)
    labels = np.array([2, 2, 2, 0])
    b, s, l = r6.filter_mega_tables(boxes, scores, labels, 512)
    assert len(b) == 3, f"expected 3 kept, got {len(b)}"
    assert list(l) == [2, 2, 0], list(l)
    assert abs(float(s[0]) - 0.8) < 1e-6
    # Empty input passes through.
    be, se, le = r6.filter_mega_tables(
        np.zeros((0, 4), dtype=np.float32),
        np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int64), 512)
    assert len(be) == 0
    # Boundary: exactly 25% (256x256) is kept (>25% drops).
    bb = np.array([[0, 0, 256, 256]], dtype=np.float32)
    b2, _, _ = r6.filter_mega_tables(
        bb, np.array([0.5], dtype=np.float32), np.array([2]), 512)
    assert len(b2) == 1, "exactly-25% box should be kept"
    print("  [PASS] filter: mega-table dropped, small tables + big "
          "person kept, empty + boundary cases OK")


if __name__ == "__main__":
    test_decode()
    test_retest()
    print("\nALL VERIFICATIONS PASSED")
