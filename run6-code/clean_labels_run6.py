#!/usr/bin/env python3
"""Clean raw teacher labels before run-6 merge (copy of run-5 clean).

Run-6 copy of run5-code/clean_labels_run5.py — same rules, run-5 file untouched.

Same rules as run 3 (clean_labels.py):
1. Drop boxes with score < 0.30.
2. Drop dining-table boxes covering >25% of the frame (zone boxes).
3. Per-image, per-class greedy NMS at IoU 0.5.
Input/output paths are CLI args (run-3 version hardcodes run3 paths).
"""
import argparse
import json
from collections import Counter, defaultdict

MIN_SCORE = 0.30
MAX_TABLE_FRAC = 0.25
NMS_IOU = 0.5


def iou(a, b):
    ax, ay, aw, ah = a["bbox"]
    bx, by, bw, bh = b["bbox"]
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    return inter / (aw * ah + bw * bh - inter)


def nms(anns):
    kept = []
    for a in sorted(anns, key=lambda x: -x.get("score", 0)):
        if all(iou(a, k) < NMS_IOU for k in kept):
            kept.append(a)
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(args.inp) as f:
        coco = json.load(f)
    dims = {im["id"]: (im["width"], im["height"]) for im in coco["images"]}
    stream_of = {im["id"]: im.get("stream", "?") for im in coco["images"]}
    total = len(coco["annotations"])
    kept = []
    dropped_score = dropped_zone = 0
    for a in coco["annotations"]:
        if a.get("score", 0) < MIN_SCORE:
            dropped_score += 1
            continue
        if a["category_id"] == 67:
            w, h = dims[a["image_id"]]
            _, _, bw, bh = a["bbox"]
            if (bw * bh) / (w * h) > MAX_TABLE_FRAC:
                dropped_zone += 1
                continue
        kept.append(a)
    by_key = defaultdict(list)
    for a in kept:
        by_key[(a["image_id"], a["category_id"])].append(a)
    final = []
    for group in by_key.values():
        final.extend(nms(group))
    for i, a in enumerate(final, 1):
        a["id"] = i
    coco["annotations"] = final
    with open(args.out, "w") as f:
        json.dump(coco, f)
    per_class = Counter(a["category_id"] for a in final)
    per_stream = Counter(stream_of[a["image_id"]] for a in final)
    print(f"total in: {total}")
    print(f"dropped score<{MIN_SCORE}: {dropped_score}")
    print(f"dropped table zone boxes: {dropped_zone}")
    print(f"after NMS: {len(final)} ({100 * len(final) / total:.1f}% kept)")
    print(f"per class (1=person, 62=chair, 67=table): {dict(per_class)}")
    print(f"per stream: {dict(per_stream)}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
