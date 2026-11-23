#!/usr/bin/env python3
"""Tag run-5 frames by mix category (worker 3).

Categories (Zain's run-5 mix): busy / empty / closed / street-outdoor.
  busy           — people sitting at tables / crowded, occupied tables
  empty          — indoor empty hall, empty tables clearly visible
  closed         — chairs upside-down / stacked on tables (CLOSED venue)
  street-outdoor — open street / outdoor cafe, patio or terrace, no people

Tagging is by EYE (no local detector on this VM; teacher runs on Kaggle).
Two modes:
  sheet <frames_dir> [out.jpg]  — contact sheet with filename labels
  apply <frames_dir> --default <cat> [--busy f1,f2] [--empty ...]
        [--closed ...] [--street-outdoor ...]
                                — writes <frames_dir>/tags.json
                                {frame: category} + prints counts.
Frames not listed take --default. CLOSED frames live in frames-closed/
instead (separate top-level dir); their tags.json says "closed".
"""
import argparse
import json
import os
import sys

from PIL import Image, ImageDraw

CATS = ("busy", "empty", "closed", "street-outdoor")


def sheet(frames_dir, out):
    files = sorted(f for f in os.listdir(frames_dir)
                   if f.lower().endswith(".jpg"))
    thumbs = []
    for f in files:
        im = Image.open(os.path.join(frames_dir, f)).convert("RGB")
        im.thumbnail((320, 180))
        thumbs.append((f, im))
    cols = 4
    cell_w, cell_h, label_h = 320, 180, 22
    rows = (len(thumbs) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * cell_w, rows * (cell_h + label_h)),
                       "white")
    draw = ImageDraw.Draw(canvas)
    for i, (f, im) in enumerate(thumbs):
        x, y = (i % cols) * cell_w, (i // cols) * (cell_h + label_h)
        canvas.paste(im, (x, y))
        draw.text((x + 4, y + cell_h + 4), f, fill="black")
    canvas.save(out, quality=85)
    print(f"{len(files)} frames -> {out}")


def apply_tags(frames_dir, default, lists):
    files = sorted(f for f in os.listdir(frames_dir)
                   if f.lower().endswith(".jpg"))
    tags = {}
    for f in files:
        tags[f] = default
    for cat, names in lists.items():
        for name in names:
            name = name.strip()
            if not name:
                continue
            if name not in tags:
                print(f"WARNING: {name} not in {frames_dir}, skipped",
                      file=sys.stderr)
                continue
            tags[name] = cat
    with open(os.path.join(frames_dir, "tags.json"), "w") as fh:
        json.dump(tags, fh, indent=1, sort_keys=True)
    counts = {c: sum(1 for v in tags.values() if v == c) for c in CATS}
    print(f"{frames_dir}: {counts}")
    return tags


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("sheet")
    p1.add_argument("frames_dir")
    p1.add_argument("out", nargs="?", default=None)
    p2 = sub.add_parser("apply")
    p2.add_argument("frames_dir")
    p2.add_argument("--default", choices=CATS, required=True)
    for cat in CATS:
        p2.add_argument("--" + cat, default="",
                        help="comma-separated frame filenames")
    args = ap.parse_args()
    if args.cmd == "sheet":
        out = args.out or (args.frames_dir.rstrip("/") + ".tagsheet.jpg")
        sheet(args.frames_dir, out)
    else:
        lists = {c: getattr(args, c.replace("-", "_")).split(",")
                 for c in CATS}
        apply_tags(args.frames_dir, args.default, lists)


if __name__ == "__main__":
    main()
