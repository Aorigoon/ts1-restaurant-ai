#!/usr/bin/env python3
"""Run-6 FP filter — re-applies the run-5 counter/booth false-positive filter
to cleaned teacher labels (run locally after the kernel output downloads).

Rules (from run-5 eye-checks; regions are xywh in 1280x720 frame space and
are scaled to each frame's actual dims):
  * Supladoz: drop table boxes with IoU > 0.5 vs the DJ booth
    (317, 404, 397, 315).
  * Bankerohan: drop table boxes with IoU > 0.5 vs the glass display
    counter (160, 308, 508, 411).
  * Lodis: drop table boxes with IoU > 0.5 vs the service counter
    (330, 535, 445, 184), AND drop ALL remaining Lodis table boxes
    (run-5 eye-check: no dining tables visible in Lodis). Use
    --keep-lodis-tables to skip the all-drop if the run-6 eye-check
    shows REAL Lodis tables (decide from the pre-filter Lodis sheet).

Only category 67 (dining table) is ever dropped. Prints per-stream
removal counts. Run-5 removed 816 boxes this way (supladoz 468,
bankerohan 47, lodis 301).
"""
import argparse
import json
from collections import Counter

REF_W, REF_H = 1280, 720
REGIONS = {
    # stream -> (x, y, w, h) in 1280x720 space
    "supladoz": (317, 404, 397, 315),
    "bankerohan": (160, 308, 508, 411),
    "lodis": (330, 535, 445, 184),
}
IOU_DROP = 0.5


def iou_xywh(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    return inter / (aw * ah + bw * bh - inter)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-lodis-tables", action="store_true",
                    help="skip the drop-ALL-Lodis-tables rule (only drop "
                    "counter-overlap boxes); use only if the eye-check "
                    "shows real Lodis tables")
    args = ap.parse_args()
    with open(args.inp) as f:
        coco = json.load(f)
    dims = {im["id"]: (im["width"], im["height"]) for im in coco["images"]}
    stream_of = {im["id"]: im.get("stream", "?") for im in coco["images"]}
    total = len(coco["annotations"])
    kept = []
    removed = Counter()
    for a in coco["annotations"]:
        if a["category_id"] != 67:
            kept.append(a)
            continue
        stream = stream_of[a["image_id"]]
        w, h = dims[a["image_id"]]
        if stream == "lodis" and not args.keep_lodis_tables:
            removed[("lodis", "all-tables")] += 1
            continue
        region = REGIONS.get(stream)
        if region is not None:
            rx, ry, rw, rh = region
            scaled = (rx * w / REF_W, ry * h / REF_H,
                      rw * w / REF_W, rh * h / REF_H)
            if iou_xywh(a["bbox"], scaled) > IOU_DROP:
                removed[(stream, "region-overlap")] += 1
                continue
        kept.append(a)
    for i, a in enumerate(kept, 1):
        a["id"] = i
    coco["annotations"] = kept
    with open(args.out, "w") as f:
        json.dump(coco, f)
    print(f"total in: {total}")
    print(f"removed: {dict(removed)} (total {sum(removed.values())})")
    print(f"kept: {len(kept)}")
    per_class = Counter(a["category_id"] for a in kept)
    print(f"per class (1=person, 62=chair, 67=table): {dict(per_class)}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
