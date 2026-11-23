#!/usr/bin/env python3
"""TS1 run-6 (best, 512-trained, P2 model) retest — SAME test sets as
run 2/run 3/run 4/run 5, changing ONLY the checkpoint + model code
(train6.py: P2 level) + the run-6 inference filter.

Reuses footage_test.py + live_restaurant_test.py via monkeypatching
(CKPT, ANNOT_DIR, SCORE_THRESH, CFG["img_size"]=512, TableDetector and
decode_detections from train6). Run-5 files are never touched; all
outputs go under this dir (run6-retest/).

RUN-6 INFERENCE FILTER: drop TABLE boxes covering >25% of the frame
(kills pavement/fence/counter mega-FPs; the rule exists in training
labels but not in inference). Applied by wrapping footage_test.detect
AND live_restaurant_test.detect (live_test bound `detect` at import,
so both names must be patched).

(a) live-restaurant 180 frames (3 streams) — thresholds 0.3 + 0.2
(b) close-up clips 197 frames — threshold 0.2
(c) 320 control on live frames ONLY if 512 gives 0 tables (rules out
    a harness bug — same control as the run-3 512 test).

Usage: ../../.venv/bin/python run6_retest.py [--skip-320-control]
Outputs: closeup_results.json, live_results.json, live_results_320.json
         (only if control runs), annotated-closeup/*.jpg,
         annotated-live/*.jpg, annotated-live-320/*.jpg
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FT = os.path.dirname(HERE)
ROOT = os.path.dirname(FT)
LIVE_DIR = os.path.join(FT, "live-restaurant")
sys.path.insert(0, FT)
sys.path.insert(0, LIVE_DIR)
sys.path.insert(0, ROOT)

import footage_test  # noqa: E402
import live_restaurant_test as live_test  # noqa: E402
from train6 import (CLASSES, CFG as CFG6, TableDetector,  # noqa: E402
                    decode_detections as decode6)

# Point the shared harness at the run-6 model code (P2, 4 levels).
footage_test.TableDetector = TableDetector
footage_test.decode_detections = decode6

RUN6_CKPT = os.path.join(ROOT, "run6/train-output/checkpoints-run6/best.pt")
# Run-6 param count (train6.py, P2 model) — measured by run6/smoke_test6.py.
RUN6_PARAMS = 5391308

# Run-6 inference filter: a real dining table never covers >25% of a
# restaurant camera frame; boxes that big are pavement / fence /
# counter false positives. Training labels already exclude them; this
# applies the same rule at inference time.
TABLE_MAX_FRAME_FRAC = 0.25
TABLE_CLASS = 2  # dining table


def filter_mega_tables(boxes, scores, labels, img_size):
    """Drop TABLE boxes covering > TABLE_MAX_FRAME_FRAC of the frame.

    boxes are numpy (N, 4) xyxy in img_size coords (decode output).
    Other classes pass through untouched. Returns filtered
    (boxes, scores, labels).
    """
    if len(boxes) == 0:
        return boxes, scores, labels
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    frac = area / float(img_size * img_size)
    keep = ~((labels == TABLE_CLASS) & (frac > TABLE_MAX_FRAME_FRAC))
    return boxes[keep], scores[keep], labels[keep]


_orig_detect = footage_test.detect


def _filtered_detect(model, tensor, cfg):
    boxes, scores, labels = _orig_detect(model, tensor, cfg)
    return filter_mega_tables(boxes, scores, labels, cfg["img_size"])


# Patch BOTH modules: live_restaurant_test did
# `from footage_test import detect`, so its own name must be patched too.
footage_test.detect = _filtered_detect
live_test.detect = _filtered_detect


def verify_ckpt():
    import torch
    from train6 import CFG, CLASSES, TableDetector
    ckpt = torch.load(RUN6_CKPT, map_location="cpu", weights_only=False)
    print(f"[ckpt] keys: {sorted(ckpt.keys())}")
    print(f"[ckpt] epoch: {ckpt.get('epoch')}, "
          f"best val mAP@0.5: {ckpt.get('best_map')}")
    print(f"[ckpt] cfg img_size: {ckpt['cfg'].get('img_size')}")
    model = TableDetector(num_classes=len(CLASSES),
                          fpn_width=CFG["fpn_width"])
    model.load_state_dict(ckpt["model_state"])  # strict
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] params: {n_params:,}")
    assert n_params == RUN6_PARAMS, f"param mismatch: {n_params}"
    assert ckpt["cfg"]["img_size"] == 512, "ckpt img_size != 512"
    assert ckpt.get("best_map") is not None and ckpt["best_map"] > 0, \
        "best_map missing/non-positive"
    model.eval()
    with torch.no_grad():
        x = torch.rand(1, 3, 512, 512)
        outs = model(x)
    print(f"[forward@512] OK — {len(outs)} groups, "
          f"shapes: {[tuple(o.shape) for g in outs for o in g]}")
    print("[verify] PASS")


def run_live(model, cfg, annot_dir, tag):
    os.makedirs(annot_dir, exist_ok=True)
    live_test.ANNOT_DIR = annot_dir
    live = {"checkpoint": RUN6_CKPT, "img_size": cfg["img_size"],
            "thresholds": list(live_test.THRESHOLDS),
            "table_margin": 0.25,
            "inference_filter": ("run 6: TABLE boxes covering >25% of the "
                                 "frame are dropped before counting"),
            "rule": ("table OCCUPIED if any person box touches the table "
                     "box expanded 25% each side; else EMPTY"),
            "clips": []}
    for clip in live_test.CLIPS:
        path = os.path.join(live_test.CLIPS_DIR, clip)
        if not os.path.exists(path):
            print(f"[skip] missing {path}")
            continue
        live["clips"].append(live_test.run_clip(model, cfg, path, clip))
    out = os.path.join(HERE, f"live_results{tag}.json")
    with open(out, "w") as f:
        json.dump(live, f, indent=2)
    return live


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-320-control", action="store_true")
    args = ap.parse_args()

    verify_ckpt()

    footage_test.CKPT = RUN6_CKPT
    footage_test.CFG["img_size"] = 512  # native training size
    cfg = dict(footage_test.CFG)
    cfg["score_thresh"] = 0.05  # decode low; filter per threshold
    model = footage_test.load_model()
    assert footage_test.CKPT == RUN6_CKPT
    assert cfg["img_size"] == 512

    print("=== (b) close-up clips @0.2, 512 input ===", flush=True)
    closeup_annot = os.path.join(HERE, "annotated-closeup")
    os.makedirs(closeup_annot, exist_ok=True)
    footage_test.ANNOT_DIR = closeup_annot
    footage_test.SCORE_THRESH = 0.2
    closeup = {"checkpoint": RUN6_CKPT, "img_size": 512,
               "score_thresh": 0.2,
               "inference_filter": ("run 6: TABLE boxes covering >25% of "
                                    "the frame are dropped before counting"),
               "table_margin": footage_test.TABLE_MARGIN, "clips": []}
    for clip in footage_test.CLIPS:
        closeup["clips"].append(footage_test.run_clip(model, cfg, clip))
    with open(os.path.join(HERE, "closeup_results.json"), "w") as f:
        json.dump(closeup, f, indent=2)

    print("=== (a) live-restaurant streams @0.3 + @0.2, 512 input ===",
          flush=True)
    live = run_live(model, cfg,
                    os.path.join(HERE, "annotated-live"), "")

    # Latency at 512 on one real frame (first frame of clip 1).
    import cv2
    cap = cv2.VideoCapture(
        os.path.join(footage_test.FOOTAGE, footage_test.CLIPS[0]))
    _, frame0 = cap.read()
    cap.release()
    tensor0 = footage_test.preprocess(frame0)
    lat = {
        "pytorch_forward_ms": footage_test.bench(
            lambda: footage_test._forward_nograd(model, tensor0),
            "PyTorch forward 512 (CPU)"),
        "pytorch_end_to_end_ms": footage_test.bench(
            lambda: footage_test.detect(model,
                                        footage_test.preprocess(frame0), cfg),
            "PyTorch end-to-end 512 incl. preprocess+decode (CPU)"),
    }
    with open(os.path.join(HERE, "latency_512.json"), "w") as f:
        json.dump(lat, f, indent=2)

    total_tables_02 = sum(
        c["per_threshold"]["0.2"]["tables"] for c in live["clips"])
    print(f"[live@512] total tables @0.2: {total_tables_02}", flush=True)

    if total_tables_02 == 0 and not args.skip_320_control:
        print("=== (c) 320 CONTROL on live frames (512 gave 0 tables) ===",
              flush=True)
        footage_test.CFG["img_size"] = 320
        cfg320 = dict(footage_test.CFG)
        cfg320["score_thresh"] = 0.05
        run_live(model, cfg320,
                 os.path.join(HERE, "annotated-live-320"), "_320")

    print("[done] closeup_results.json + live_results.json + "
          "annotated frames written", flush=True)


if __name__ == "__main__":
    main()
