#!/usr/bin/env python3
"""Find the best frames for Zain's occupancy demo: ~10-12 tables, several
with people sitting (BOOKED), rest FREE.

Sources:
  A. Teacher clean labels (dinner frames, 520): labels_clean.json + frames/
  B. TableMate valid/test (original CCTV images): tablemate-ts1/*.json
     + roboflow/tablemate/{valid,test}/ (people + waiter -> person)

Prints ranked candidates per source. No rendering here.
"""
import json
import os
from collections import defaultdict

BASE = os.path.expanduser("~/workspace/restaurant-ai")
TL = os.path.join(BASE, "run3-data/teacher-labels")
TM = os.path.join(BASE, "run3-data")


def rank(coco, source, topn=12, min_tables=3):
    by_img = defaultdict(list)
    for a in coco["annotations"]:
        by_img[a["image_id"]].append(a)
    rows = []
    for im in coco["images"]:
        anns = by_img.get(im["id"], [])
        t = sum(1 for a in anns if a["category_id"] == 67)
        p = sum(1 for a in anns if a["category_id"] == 1)
        c = sum(1 for a in anns if a["category_id"] == 62)
        if t >= min_tables:
            rows.append((t, p, c, im["file_name"]))
    # Prefer many tables, then many persons.
    rows.sort(key=lambda r: (r[0], r[1]), reverse=True)
    print(f"--- {source}: {len(rows)} frames with >={min_tables} tables "
          f"(top {topn}) ---")
    for t, p, c, fn in rows[:topn]:
        print(f"  tables={t:2d} persons={p:2d} chairs={c:2d}  {fn}")
    return rows


def main():
    with open(os.path.join(TL, "labels_clean.json")) as f:
        rank(json.load(f), "TEACHER dinner frames (clean)")
    for split in ("valid", "test"):
        with open(os.path.join(TM, "tablemate-ts1", f"{split}.json")) as f:
            rank(json.load(f), f"TABLEMATE {split} (CCTV)",
                 topn=15, min_tables=5)


if __name__ == "__main__":
    main()
