#!/usr/bin/env python3
"""TS1 run 2 (best.pt) — REAL restaurant interior live-stream test.

Wide corner-view footage from inside restaurants (live streams, or
recorded fixed corner CCTV-style views as fallback). Primary metric:
per-table status (OCCUPIED vs EMPTY) — the product goal. Chair-level
association is a secondary note only (chair recall ~2% on prior tests).

Reuses model/decode/annotate helpers from ../footage_test.py.

Usage:
    ../../.venv/bin/python live_restaurant_test.py
Outputs (this dir): results.json, annotated/*.jpg
Clips (this dir/clips): 60 s captures, see streams.md for sources.
"""
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
ROOT = os.path.dirname(PARENT)
sys.path.insert(0, PARENT)
sys.path.insert(0, ROOT)
from footage_test import (CFG, CLASSES, annotate, detect, load_model,  # noqa: E402
                          pick_annotated, preprocess, table_occupied)

CLIPS_DIR = os.path.join(HERE, "clips")
ANNOT_DIR = os.path.join(HERE, "annotated")
CLIPS = ["marunuma_restaurant_japan.mp4", "lyns_food_haus_davao.mp4",
         "supladoz_restobar_davao.mp4"]
THRESHOLDS = (0.3, 0.2)


def empty_stats():
    return {"tables": 0, "occupied": 0, "empty": 0, "persons": 0,
            "chairs": 0, "frames_with_table": 0}


def run_clip(model, cfg, path, clip):
    """Decode once at 0.05, filter to each threshold. Returns stats."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    stride = max(1, round(fps))  # ~1 frame/second
    stats = {"clip": clip, "fps": round(fps, 2), "sampled": 0,
             "max_table_score": 0.0, "max_chair_score": 0.0,
             "per_threshold": {str(t): empty_stats() for t in THRESHOLDS},
             "frames": []}
    frames03, frames02 = [], []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            t = idx / fps
            boxes, scores, labels = detect(model, preprocess(frame), cfg)
            for cls, key in ((2, "max_table_score"),
                             (1, "max_chair_score")):
                cs = scores[labels == cls]
                if len(cs):
                    stats[key] = max(stats[key], round(float(cs.max()), 3))
            f = {"t": round(t, 1)}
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
                rec = {"t": round(t, 1), "frame": frame, "boxes": b,
                       "scores": s, "labels": l, "statuses": st,
                       "n_tables": len(tables)}
                (frames03 if th == 0.3 else frames02).append(rec)
            stats["sampled"] += 1
            stats["frames"].append(f)
        idx += 1
    cap.release()

    picks = [(f, "03") for f in pick_annotated(frames03)]
    if stats["per_threshold"]["0.2"]["tables"] > \
            stats["per_threshold"]["0.3"]["tables"]:
        extra = [f for f in pick_annotated(frames02)
                 if f["n_tables"] > 0][:2]
        picks += [(f, "02") for f in extra]
    for f, tag in picks:
        out = os.path.join(
            ANNOT_DIR, f"{clip[:-4]}_t{int(f['t']):03d}s_th{tag}.jpg")
        cv2.imwrite(out, cv2.cvtColor(annotate(
            f["frame"], f["boxes"], f["scores"], f["labels"],
            f["statuses"]), cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 90])
        stats.setdefault("annotated", []).append(os.path.basename(out))
    d03 = stats["per_threshold"]["0.3"]
    d02 = stats["per_threshold"]["0.2"]
    print(f"[clip] {clip}: {stats['sampled']} frames | @0.3: "
          f"{d03['tables']} tables ({d03['occupied']} occ / "
          f"{d03['empty']} empty), {d03['persons']} persons, "
          f"{d03['chairs']} chairs | @0.2: {d02['tables']} tables "
          f"({d02['occupied']} occ / {d02['empty']} empty), "
          f"{d02['persons']} persons, {d02['chairs']} chairs | "
          f"max table {stats['max_table_score']}, "
          f"max chair {stats['max_chair_score']}", flush=True)
    return stats


def main():
    os.makedirs(ANNOT_DIR, exist_ok=True)
    cfg = dict(CFG)
    cfg["score_thresh"] = 0.05  # decode low; filter per threshold
    model = load_model()
    results = {"checkpoint": os.path.join(
        ROOT, "kaggle-run2/checkpoints-v2/best.pt"),
        "thresholds": list(THRESHOLDS), "table_margin": 0.25,
        "rule": ("table OCCUPIED if any person box touches the table "
                 "box expanded 25% each side; else EMPTY"),
        "clips": []}
    for clip in CLIPS:
        path = os.path.join(CLIPS_DIR, clip)
        if not os.path.exists(path):
            print(f"[skip] missing {path}")
            continue
        results["clips"].append(run_clip(model, cfg, path, clip))
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("[done] results.json + annotated frames written", flush=True)


if __name__ == "__main__":
    main()
