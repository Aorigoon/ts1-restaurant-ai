#!/usr/bin/env python3
"""Render copy-paste augmentation samples for the run-6 report.

Picks 4 real teacher-labeled frames that contain small tables, renders
each once WITHOUT copy-paste (orig_N.jpg) and once WITH it (aug_N.jpg),
with pasted boxes drawn in magenta so the augmentation is visible.

CPU only. Run from ~/workspace/restaurant-ai:
    .venv/bin/python run6/render_aug_samples.py
"""
import json
import os
import random
import sys

import torch
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "aug-samples")
sys.path.insert(0, ROOT)

import train6

FRAMES_DIR = os.path.join(ROOT, "run5/teacher-frames-flat")
LABELS_JSON = os.path.join(ROOT, "run5/labels/labels_clean_filtered.json")

COLORS = {0: (255, 60, 60), 1: (60, 200, 90), 2: (70, 130, 255)}
NAMES = {0: "person", 1: "chair", 2: "table"}
PASTED = (255, 0, 255)  # magenta = copy-pasted box


def build_index():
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
    return index


def pick_frames(index, n=4):
    """Frames with >=2 small tables at 512 (paste candidates)."""
    picks = []
    for item in index:
        sx, sy = 512 / item["width"], 512 / item["height"]
        small = 0
        for b, l in zip(item["boxes"], item["labels"]):
            if l != 2:
                continue
            w, h = (b[2] - b[0]) * sx, (b[3] - b[1]) * sy
            if 8 <= min(w, h) and max(w, h) < 64:
                small += 1
        if small >= 2:
            picks.append(item)
        if len(picks) >= n:
            break
    return picks


def draw(img_t, boxes, labels, n_orig):
    img = Image.fromarray(
        (img_t.permute(1, 2, 0).numpy() * 255).astype("uint8"))
    d = ImageDraw.Draw(img)
    for k, (b, l) in enumerate(zip(boxes.tolist(), labels.tolist())):
        pasted = k >= n_orig
        color = PASTED if pasted else COLORS[l]
        d.rectangle(b, outline=color, width=4 if pasted else 2)
        d.text((b[0] + 2, max(b[1] - 12, 0)),
               ("PASTED " if pasted else "") + NAMES[l], fill=color)
    return img


def main():
    os.makedirs(OUT, exist_ok=True)
    index = build_index()
    picks = pick_frames(index, 4)
    print(f"[aug] picked {len(picks)} frames with >=2 small tables")
    for k, item in enumerate(picks, 1):
        ds_off = train6.CocoDetDataset([item], 512, augment=True,
                                       copy_paste=False)
        ds_on = train6.CocoDetDataset([item], 512, augment=True,
                                      copy_paste=True)
        # Same seed -> same flip/jitter; pasted boxes append at the end.
        random.seed(100 + k)
        img_off, tgt_off = ds_off[0]
        random.seed(100 + k)
        img_on, tgt_on = ds_on[0]
        n_orig = len(tgt_off["boxes"])
        n_pasted = len(tgt_on["boxes"]) - n_orig
        draw(img_off, tgt_off["boxes"], tgt_off["labels"],
             n_orig).save(os.path.join(OUT, f"orig_{k}.jpg"), quality=90)
        draw(img_on, tgt_on["boxes"], tgt_on["labels"],
             n_orig).save(os.path.join(OUT, f"aug_{k}.jpg"), quality=90)
        print(f"[aug] {os.path.basename(item['file'])}: "
              f"{n_orig} orig boxes, {n_pasted} pasted -> "
              f"orig_{k}.jpg / aug_{k}.jpg")
        assert n_pasted > 0, f"no paste happened on sample {k}!"
    print(f"[aug] wrote {len(picks) * 2} images to {OUT}")


if __name__ == "__main__":
    main()
