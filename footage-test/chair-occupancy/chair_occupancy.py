#!/usr/bin/env python3
"""TS1 run 2 (best.pt, epoch 14) — chair-level occupancy test.

Zain's scope (2026-11-15 22:41): detecting the table is not enough —
for every table, detect its chairs and whether someone is SITTING on
each chair. That is the real occupancy.

Reuses model/decode/preprocess from ../footage_test.py; this file only
adds the chair<->table and person<->chair association logic.

Association rules (all thresholds at the top, tunable):
- Chair -> Table: a chair belongs to a table if the chair box
  intersects the table box expanded by TABLE_MARGIN (25%) on every
  side. If several tables match, the chair goes to the one with the
  largest intersection area. No match -> "unlinked" chair (its table
  was not detected, or the chair sits far from any table).
- Person -> Chair (seated): a chair is OCCUPIED if a person box
  overlaps it by >= SIT_OVERLAP (20%) of the chair box area. A seated
  diner's box sits on the chair back/seat; a passer-by only grazes it.
  This is a heuristic — validated by eye on the annotated frames.
- Per-table verdict: table + chair count + occupied/empty counts. A
  table with zero detected chairs reports "chairs not detected" — it
  never claims EMPTY from missing detections.

Threshold 0.2 (0.3 finds no tables/chairs at all on this footage).

Usage:
    ../../.venv/bin/python chair_occupancy.py
Outputs (this dir): results.json, results.md, annotated/*.jpg
"""
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
ROOT = os.path.dirname(PARENT)
sys.path.insert(0, PARENT)
sys.path.insert(0, ROOT)
from footage_test import (BOX_COLORS, CFG, CLASSES, detect, load_model,  # noqa: E402
                          preprocess)

FOOTAGE = os.path.join(ROOT, "test_footage")
CLIPS = ["nyc_outdoor_dining_street_1.mp4",
         "nyc_outdoor_dining_street_2.mp4",
         "nyc_outdoor_dining_closeup.mp4",
         "la_empty_patio_tables.mp4"]
ANNOT_DIR = os.path.join(HERE, "annotated")

SCORE_THRESH = 0.2    # 0.3 finds 0 tables / 0 chairs on this footage
TABLE_MARGIN = 0.25   # chair belongs to table if it touches the table
                      # box expanded 25% on every side
SIT_OVERLAP = 0.20    # person box must cover >=20% of the chair box
                      # area to count as sitting on it
N_ANNOTATED = 3       # annotated frames saved per clip

CHAIR_OCCUPIED = (255, 140, 0)   # orange
CHAIR_EMPTY = (40, 200, 80)      # green
CHAIR_UNLINKED = (180, 80, 200)  # purple (no table found nearby)


def box_area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersect_area(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h)


def expand_box(b, margin):
    x1, y1, x2, y2 = b
    w, h = x2 - x1, y2 - y1
    return (x1 - margin * w, y1 - margin * h,
            x2 + margin * w, y2 + margin * h)


def associate(persons, chairs, tables):
    """Chair-level occupancy for one frame.

    persons/chairs/tables: lists of (box, score) in 320x320 coords.
    Returns (table_records, unlinked_chairs) where each table record
    is {"box", "score", "chairs": [{"box", "score", "occupied",
    "sit_overlap"}]} and unlinked chairs carry the same chair dicts.
    """
    table_records = [{"box": tb, "score": ts, "chairs": []}
                     for tb, ts in tables]
    expanded = [expand_box(tb, TABLE_MARGIN) for tb, _ in tables]
    unlinked = []
    for cb, cs in chairs:
        # Assign to the table whose expanded box overlaps most.
        best_i, best_area = -1, 0.0
        for i, eb in enumerate(expanded):
            a = intersect_area(cb, eb)
            if a > best_area:
                best_i, best_area = i, a
        # Seated? Any person covering >= SIT_OVERLAP of the chair.
        best_overlap = 0.0
        for pb, _ in persons:
            ov = intersect_area(pb, cb) / max(box_area(cb), 1e-6)
            best_overlap = max(best_overlap, ov)
        chair_rec = {"box": cb, "score": cs,
                     "occupied": bool(best_overlap >= SIT_OVERLAP),
                     "sit_overlap": round(float(best_overlap), 3)}
        if best_i >= 0:
            table_records[best_i]["chairs"].append(chair_rec)
        else:
            unlinked.append(chair_rec)
    return table_records, unlinked


def annotate(frame_bgr, persons, table_records, unlinked):
    """Tables blue, chairs green (EMPTY) / orange (OCCUPIED) / purple
    (unlinked), persons red. Each table is tagged with its chair
    count and occupied/empty split, or 'chairs not detected'."""
    h0, w0 = frame_bgr.shape[:2]
    sx, sy = w0 / CFG["img_size"], h0 / CFG["img_size"]
    img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)

    def draw_box(box, color, text):
        x1, y1, x2, y2 = (box[0] * sx, box[1] * sy,
                          box[2] * sx, box[3] * sy)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        draw.text((x1 + 2, max(y1 - 14, 0)), text, fill=color)

    for pb, ps in persons:
        draw_box(pb, BOX_COLORS["person"], f"person {ps:.2f}")
    for rec in table_records:
        occ = sum(c["occupied"] for c in rec["chairs"])
        n = len(rec["chairs"])
        tag = (f"{n} chairs ({occ} occ/{n - occ} empty)" if n
               else "chairs not detected")
        draw_box(rec["box"], BOX_COLORS["dining table"],
                 f"table {rec['score']:.2f} — {tag}")
        for c in rec["chairs"]:
            color = CHAIR_OCCUPIED if c["occupied"] else CHAIR_EMPTY
            tag = "OCCUPIED" if c["occupied"] else "EMPTY"
            draw_box(c["box"], color,
                     f"chair {tag} {c['score']:.2f}")
    for c in unlinked:
        draw_box(c["box"], CHAIR_UNLINKED,
                 f"chair unlinked {c['score']:.2f}")
    return np.asarray(img)


def pick_annotated(frames):
    """Up to N_ANNOTATED frames per clip: prefer frames with tables AND
    chairs, then tables only, spread >=5 s apart; fill evenly."""
    def key(f):
        has_t = len(f["tables"]) > 0
        has_c = bool(any(len(t["chairs"]) for t in f["tables"])
                     or f["unlinked"])
        return (has_t and has_c, has_t,
                sum(len(t["chairs"]) for t in f["tables"]))
    ranked = sorted(frames, key=key, reverse=True)
    picks, picked_t = [], []
    for f in ranked:
        if all(abs(f["t"] - t) >= 5 for t in picked_t):
            picks.append(f)
            picked_t.append(f["t"])
        if len(picks) == N_ANNOTATED:
            break
    if len(picks) < N_ANNOTATED:
        step = max(1, len(frames) // (N_ANNOTATED - len(picks)))
        for f in frames[::step]:
            if f not in picks:
                picks.append(f)
            if len(picks) == N_ANNOTATED:
                break
    return sorted(picks, key=lambda f: f["t"])


def run_clip(model, cfg, clip):
    path = os.path.join(FOOTAGE, clip)
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    stride = max(1, round(fps))  # ~1 frame/second
    stats = {"clip": clip, "fps": round(fps, 2), "sampled": 0,
             "tables": 0, "chairs": 0, "chairs_linked": 0,
             "chairs_unlinked": 0, "chairs_occupied": 0,
             "chairs_empty": 0, "persons": 0,
             "tables_with_chairs": 0, "tables_without_chairs": 0,
             "frames_with_table": 0, "frames_with_chair": 0,
             "max_table_score": 0.0, "max_chair_score": 0.0,
             "frames": []}
    frames = []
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
            keep = scores >= SCORE_THRESH
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
            persons = [(b, float(s)) for b, s in
                       zip(boxes[labels == 0], scores[labels == 0])]
            chairs = [(b, float(s)) for b, s in
                      zip(boxes[labels == 1], scores[labels == 1])]
            tables = [(b, float(s)) for b, s in
                      zip(boxes[labels == 2], scores[labels == 2])]
            table_records, unlinked = associate(persons, chairs, tables)
            n_linked = sum(len(r["chairs"]) for r in table_records)
            n_occ = sum(c["occupied"] for r in table_records
                        for c in r["chairs"])
            stats["sampled"] += 1
            stats["tables"] += len(tables)
            stats["chairs"] += len(chairs)
            stats["chairs_linked"] += n_linked
            stats["chairs_unlinked"] += len(unlinked)
            stats["chairs_occupied"] += n_occ
            stats["chairs_empty"] += n_linked - n_occ
            stats["persons"] += len(persons)
            stats["tables_with_chairs"] += sum(
                1 for r in table_records if r["chairs"])
            stats["tables_without_chairs"] += sum(
                1 for r in table_records if not r["chairs"])
            stats["frames_with_table"] += bool(len(tables))
            stats["frames_with_chair"] += bool(len(chairs))
            frames.append({"t": round(t, 1), "frame": frame,
                           "persons": persons, "tables": table_records,
                           "unlinked": unlinked})
        idx += 1
    cap.release()
    for f in pick_annotated(frames):
        out = os.path.join(ANNOT_DIR,
                           f"{clip[:-4]}_t{int(f['t']):03d}s.jpg")
        cv2.imwrite(out, cv2.cvtColor(
            annotate(f["frame"], f["persons"], f["tables"], f["unlinked"]),
            cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        f["annotated"] = os.path.basename(out)
    for f in frames:
        del f["frame"]
        f["persons"] = [{"box": [round(float(v), 1) for v in b],
                         "score": round(s, 3)} for b, s in f["persons"]]
        for r in f["tables"]:
            r["box"] = [round(float(v), 1) for v in r["box"]]
            r["score"] = round(r["score"], 3)
            for c in r["chairs"]:
                c["box"] = [round(float(v), 1) for v in c["box"]]
                c["score"] = round(c["score"], 3)
        for c in f["unlinked"]:
            c["box"] = [round(float(v), 1) for v in c["box"]]
            c["score"] = round(c["score"], 3)
    stats["frames"] = frames
    print(f"[clip] {clip}: {stats['sampled']} frames, "
          f"{stats['tables']} tables, {stats['chairs']} chairs "
          f"({stats['chairs_linked']} linked / "
          f"{stats['chairs_unlinked']} unlinked, "
          f"{stats['chairs_occupied']} occ / {stats['chairs_empty']} empty), "
          f"{stats['persons']} persons, tables w/o chairs: "
          f"{stats['tables_without_chairs']}", flush=True)
    return stats


def main():
    os.makedirs(ANNOT_DIR, exist_ok=True)
    cfg = dict(CFG)
    cfg["score_thresh"] = 0.05  # decode low; run_clip filters to 0.2
    model = load_model()
    results = {"checkpoint": os.path.join(
        ROOT, "kaggle-run2/checkpoints-v2/best.pt"),
        "score_thresh": SCORE_THRESH, "table_margin": TABLE_MARGIN,
        "sit_overlap": SIT_OVERLAP,
        "rules": {
            "chair_to_table": "chair box intersects table box "
            "expanded 25% each side; ties go to max intersection area",
            "person_to_chair": "OCCUPIED if a person box covers >=20% "
            "of the chair box area",
            "no_chairs": "table with 0 detected chairs reports "
            "'chairs not detected', never EMPTY",
        },
        "clips": []}
    for clip in CLIPS:
        results["clips"].append(run_clip(model, cfg, clip))
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("[done] results.json + annotated frames written", flush=True)


if __name__ == "__main__":
    main()
