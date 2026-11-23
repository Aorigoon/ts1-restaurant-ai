#!/usr/bin/env python3
"""TS1 run 2 (best.pt) — SLICED inference test (SAHI-style), no training.

Why: on the wide-view live-restaurant clips (1280x720) the full frame is
resized to 320x320, so a distant table (~40x30 px) becomes ~10x8 px and
the model never sees it (0 tables in 180 frames, max score 0.08-0.12).
Slicing gives each table 2-3x more pixels in the model input.

Method: cut each frame into overlapping crops (2x2 or 3x3 grid, 20%
overlap), run best.pt on each crop, map boxes back to full-frame pixel
coords, drop boxes cut by an interior slice edge (the overlapping
neighbour slice sees that object whole), merge across slices with NMS
(IoU 0.5, per class). Thresholds 0.2 and 0.3 (decode at 0.05, filter).

Usage:
    ../../.venv/bin/python sliced_test.py --frames sample --grids 2,3
    ../../.venv/bin/python sliced_test.py --frames full --grids 3 --engine both
Outputs (this dir): results.json, results_sample.json, annotated/*.jpg
Clips: ../live-restaurant/clips/ (test-only, no redistribution).
"""
import argparse
import json
import os
import statistics
import sys
import time

import cv2
import numpy as np
import torch
from torchvision.ops import batched_nms

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
ROOT = os.path.dirname(PARENT)
LIVE = os.path.join(PARENT, "live-restaurant")
sys.path.insert(0, PARENT)
sys.path.insert(0, ROOT)
from footage_test import (CFG, CLASSES, ONNX_PATH, annotate, detect,  # noqa: E402
                          load_model, pick_annotated, preprocess,
                          table_occupied)
from train import decode_detections  # noqa: E402

CLIPS_DIR = os.path.join(LIVE, "clips")
ANNOT_DIR = os.path.join(HERE, "annotated")
CLIPS = ["marunuma_restaurant_japan.mp4", "lyns_food_haus_davao.mp4",
         "supladoz_restobar_davao.mp4"]
THRESHOLDS = (0.3, 0.2)
OVERLAP = 0.2
MERGE_IOU = 0.5
EDGE_MARGIN = 2.0  # px: box this close to an interior slice edge is cut
SAMPLE_TIMES = list(range(0, 60, 6))  # 10 frames/clip: t=0,6,...,54


def slice_grid(w, h, n, overlap=OVERLAP):
    """n x n overlapping slices covering the frame (pixel coords)."""
    sw = w / (n - (n - 1) * overlap)
    sh = h / (n - (n - 1) * overlap)
    stepx, stepy = sw * (1 - overlap), sh * (1 - overlap)
    slices = []
    for j in range(n):
        for i in range(n):
            x1, y1 = round(i * stepx), round(j * stepy)
            x2 = w if i == n - 1 else round(x1 + sw)
            y2 = h if j == n - 1 else round(y1 + sh)
            slices.append((x1, y1, x2, y2))
    return slices


def detect_sliced(frame_bgr, n, detect_fn):
    """Run detect_fn on each slice; return merged boxes in full-frame
    pixel coords (boxes, scores, labels as numpy arrays)."""
    h0, w0 = frame_bgr.shape[:2]
    all_b, all_s, all_l = [], [], []
    for (x1, y1, x2, y2) in slice_grid(w0, h0, n):
        crop = frame_bgr[y1:y2, x1:x2]
        b, s, l = detect_fn(preprocess(crop))
        if len(b) == 0:
            continue
        cw, ch = x2 - x1, y2 - y1
        b = b.astype(np.float64).copy()
        b[:, [0, 2]] = b[:, [0, 2]] * (cw / CFG["img_size"]) + x1
        b[:, [1, 3]] = b[:, [1, 3]] * (ch / CFG["img_size"]) + y1
        # Drop boxes cut by an interior slice edge (object continues
        # into the neighbour slice, which sees it whole thanks to the
        # overlap). Frame edges are real edges: keep those boxes.
        keep = np.ones(len(b), dtype=bool)
        if x1 > 0:
            keep &= b[:, 0] > x1 + EDGE_MARGIN
        if x2 < w0:
            keep &= b[:, 2] < x2 - EDGE_MARGIN
        if y1 > 0:
            keep &= b[:, 1] > y1 + EDGE_MARGIN
        if y2 < h0:
            keep &= b[:, 3] < y2 - EDGE_MARGIN
        all_b.append(b[keep])
        all_s.append(s[keep])
        all_l.append(l[keep])
    if not all_b:
        return (np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=np.int64))
    boxes = np.concatenate(all_b)
    scores = np.concatenate(all_s)
    labels = np.concatenate(all_l)
    keep = batched_nms(torch.from_numpy(boxes.astype(np.float32)),
                       torch.from_numpy(scores.astype(np.float32)),
                       torch.from_numpy(labels.astype(np.int64)),
                       MERGE_IOU)
    k = keep.numpy()
    return boxes[k], scores[k], labels[k]


def to_320(boxes, w0, h0):
    """Full-frame pixel boxes -> 320x320 space (for annotate())."""
    b = boxes.astype(np.float64).copy()
    b[:, [0, 2]] *= CFG["img_size"] / w0
    b[:, [1, 3]] *= CFG["img_size"] / h0
    return b


def empty_stats():
    return {"tables": 0, "occupied": 0, "empty": 0, "persons": 0,
            "chairs": 0, "frames_with_table": 0}


def run_clip(detect_fn, grid, path, clip, times):
    """Sample the clip at `times` (seconds); decode once at 0.05, filter
    to each threshold. Boxes stay in full-frame pixel coords."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    stats = {"clip": clip, "grid": f"{grid}x{grid}", "fps": round(fps, 2),
             "sampled": 0, "max_table_score": 0.0, "max_chair_score": 0.0,
             "per_threshold": {str(t): empty_stats() for t in THRESHOLDS},
             "frames": []}
    frames02, frames03 = [], []
    for t_sec in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t_sec * 1000.0)
        ok, frame = cap.read()
        if not ok:
            print(f"[warn] {clip}: no frame at t={t_sec}s")
            continue
        h0, w0 = frame.shape[:2]
        boxes, scores, labels = detect_sliced(frame, grid, detect_fn)
        for cls, key in ((2, "max_table_score"), (1, "max_chair_score")):
            cs = scores[labels == cls]
            if len(cs):
                stats[key] = max(stats[key], round(float(cs.max()), 3))
        f = {"t": float(t_sec)}
        for th in THRESHOLDS:
            keep = scores >= th
            b, s, l = boxes[keep], scores[keep], labels[keep]
            persons = b[l == 0]
            tables = b[l == 2]
            st = [table_occupied(tb, persons) for tb in tables]
            d = stats["per_threshold"][str(th)]
            d["tables"] += len(tables)
            d["occupied"] += sum(st)
            d["empty"] += len(st) - sum(st)
            d["persons"] += len(persons)
            d["chairs"] += int((l == 1).sum())
            d["frames_with_table"] += bool(len(tables))
            f[f"tables@{th}"] = len(tables)
            f[f"persons@{th}"] = len(persons)
            f[f"chairs@{th}"] = int((l == 1).sum())
            rec = {"t": float(t_sec), "frame": frame, "boxes": b,
                   "scores": s, "labels": l, "statuses": st,
                   "n_tables": len(tables)}
            (frames03 if th == 0.3 else frames02).append(rec)
        # Keep 0.2 boxes for the JSON (verification + debugging).
        keep02 = scores >= 0.2
        f["boxes@0.2"] = [[round(float(v), 1) for v in box]
                          for box in boxes[keep02]]
        f["scores@0.2"] = [round(float(v), 3) for v in scores[keep02]]
        f["labels@0.2"] = [CLASSES[int(v)] for v in labels[keep02]]
        stats["sampled"] += 1
        stats["frames"].append(f)
    cap.release()

    # Annotated frames: prefer frames with tables (0.2 first, then 0.3).
    picks = [(r, "02") for r in pick_annotated(frames02)]
    if stats["per_threshold"]["0.3"]["tables"] > 0:
        picks += [(r, "03") for r in pick_annotated(frames03)
                  if r["n_tables"] > 0][:2]
    for r, tag in picks:
        out = os.path.join(
            ANNOT_DIR,
            f"{clip[:-4]}_g{grid}x{grid}_t{int(r['t']):03d}s_th{tag}.jpg")
        cv2.imwrite(out, cv2.cvtColor(annotate(
            r["frame"], to_320(r["boxes"], w0, h0), r["scores"],
            r["labels"], r["statuses"]), cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 90])
        stats.setdefault("annotated", []).append(os.path.basename(out))
    for r in frames02 + frames03:  # drop big arrays before JSON dump
        r.pop("frame", None)
    d03 = stats["per_threshold"]["0.3"]
    d02 = stats["per_threshold"]["0.2"]
    print(f"[clip] {clip} {grid}x{grid}: {stats['sampled']} frames | "
          f"@0.3: {d03['tables']} tables ({d03['occupied']} occ / "
          f"{d03['empty']} empty), {d03['persons']} pers, {d03['chairs']} "
          f"ch | @0.2: {d02['tables']} tables ({d02['occupied']} occ / "
          f"{d02['empty']} empty), {d02['persons']} pers, {d02['chairs']} "
          f"ch | max table {stats['max_table_score']}, "
          f"max chair {stats['max_chair_score']}", flush=True)
    return stats


def bench_sliced(detect_fn, grid, frame, iters=10, warmup=2):
    for _ in range(warmup):
        detect_sliced(frame, grid, detect_fn)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        detect_sliced(frame, grid, detect_fn)
        times.append((time.perf_counter() - t0) * 1000)
    res = {"mean_ms": round(statistics.mean(times), 1),
           "median_ms": round(statistics.median(times), 1),
           "min_ms": round(min(times), 1),
           "max_ms": round(max(times), 1),
           "n": iters}
    print(f"[bench] sliced {grid}x{grid}: mean {res['mean_ms']} ms, "
          f"median {res['median_ms']} ms (n={iters})", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", choices=["sample", "full"],
                    default="sample")
    ap.add_argument("--grids", default="2,3")
    ap.add_argument("--engine", choices=["pytorch", "onnx", "both"],
                    default="pytorch")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    grids = [int(g) for g in args.grids.split(",")]
    times = SAMPLE_TIMES if args.frames == "sample" else list(range(60))
    out_name = args.out or (f"results_{args.frames}.json")

    os.makedirs(ANNOT_DIR, exist_ok=True)
    cfg = dict(CFG)
    cfg["score_thresh"] = 0.05  # decode low; filter per threshold
    model = load_model()

    engines = {}
    if args.engine in ("pytorch", "both"):
        engines["pytorch"] = lambda t: detect(model, t, cfg)
    if args.engine in ("onnx", "both"):
        import onnxruntime as ort
        sess = ort.InferenceSession(ONNX_PATH,
                                    providers=["CPUExecutionProvider"])

        def detect_onnx(tensor):
            outs = sess.run(None, {"input": tensor.unsqueeze(0).numpy()})
            cls_out = [torch.from_numpy(o) for o in outs[0:3]]
            reg_out = [torch.from_numpy(o) for o in outs[3:6]]
            ctr_out = [torch.from_numpy(o) for o in outs[6:9]]
            det = decode_detections(cls_out, reg_out, ctr_out, model,
                                    cfg)[0]
            return (det["boxes"].numpy(), det["scores"].numpy(),
                    det["labels"].numpy())

        engines["onnx"] = detect_onnx

    results = {"checkpoint": os.path.join(
        ROOT, "kaggle-run2/checkpoints-v2/best.pt"),
        "method": "sliced inference (SAHI-style)",
        "overlap": OVERLAP, "merge_iou": MERGE_IOU,
        "edge_margin_px": EDGE_MARGIN,
        "phase": args.frames, "thresholds": list(THRESHOLDS),
        "table_margin": 0.25,
        "rule": ("table OCCUPIED if any person box touches the table "
                 "box expanded 25% each side; else EMPTY"),
        "runs": [], "latency": {}}

    # One real frame for latency (Lyn's t=0: tables + people in view).
    cap = cv2.VideoCapture(os.path.join(CLIPS_DIR, CLIPS[1]))
    cap.set(cv2.CAP_PROP_POS_MSEC, 0)
    _, bench_frame = cap.read()
    cap.release()

    for eng_name, detect_fn in engines.items():
        for grid in grids:
            run = {"engine": eng_name, "grid": f"{grid}x{grid}",
                   "clips": []}
            for clip in CLIPS:
                path = os.path.join(CLIPS_DIR, clip)
                if not os.path.exists(path):
                    print(f"[skip] missing {path}")
                    continue
                run["clips"].append(
                    run_clip(detect_fn, grid, path, clip, times))
            results["runs"].append(run)
            results["latency"][f"{eng_name}_{grid}x{grid}_ms"] = \
                bench_sliced(detect_fn, grid, bench_frame)

    with open(os.path.join(HERE, out_name), "w") as f:
        json.dump(results, f, indent=2)
    print(f"[done] {out_name} + annotated frames written", flush=True)


if __name__ == "__main__":
    main()
