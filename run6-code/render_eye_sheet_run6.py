#!/usr/bin/env python3
"""Render eye-check sheets for run-6 labels (local, after clean + filter).

Draws boxes on local frame copies and tiles them into sheets, like run 5's
eye-sheet1-dense.jpg. Usage:
  render_eye_sheet_run6.py --labels labels_clean_filtered.json
      --frames-dirs run5-data/frames run5-data/frames-base-supladoz
      --out-dir run6/labels --streams marunuma supladoz --per-stream 6

Colors: table=green, chair=orange, person=blue. Each box is labeled with
its class + score. Small boxes (<1% frame area) get a thicker outline so
distant tables are visible on the sheet. Prints the list of sheets saved.
"""
import argparse
import json
import os
from collections import defaultdict

from PIL import Image, ImageDraw, ImageFont

COLORS = {67: (0, 200, 0), 62: (255, 140, 0), 1: (0, 120, 255)}
NAMES = {67: "table", 62: "chair", 1: "person"}
TILE_W, TILE_H = 640, 360
COLS = 2


def find_font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def index_frames(dirs):
    idx = {}
    for d in dirs:
        for root, _, files in os.walk(d):
            for f in files:
                if f.endswith(".jpg"):
                    idx.setdefault(f, os.path.join(root, f))
    return idx


def draw_frame(path, anns, font):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    sx, sy = TILE_W / w, TILE_H / h
    img = img.resize((TILE_W, TILE_H))
    d = ImageDraw.Draw(img)
    for a in anns:
        x, y, bw, bh = a["bbox"]
        frac = (bw * bh) / (w * h)
        x0, y0, x1, y1 = x * sx, y * sy, (x + bw) * sx, (y + bh) * sy
        color = COLORS.get(a["category_id"], (255, 255, 255))
        width = 3 if frac < 0.01 else 2
        d.rectangle([x0, y0, x1, y1], outline=color, width=width)
        label = f"{NAMES.get(a['category_id'], '?')} {a.get('score', 0):.2f}"
        if frac < 0.01:
            label += " SMALL"
        tw = d.textlength(label, font=font)
        ty = max(0, y0 - 16)
        d.rectangle([x0, ty, x0 + tw + 4, ty + 15], fill=color)
        d.text((x0 + 2, ty + 1), label, fill=(0, 0, 0), font=font)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--frames-dirs", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--streams", nargs="+", default=None,
                    help="streams to sheet (default: all)")
    ap.add_argument("--per-stream", type=int, default=6)
    ap.add_argument("--tag", default="",
                    help="suffix for sheet filenames, e.g. 'prefilter'")
    args = ap.parse_args()

    with open(args.labels) as f:
        coco = json.load(f)
    by_img = defaultdict(list)
    for a in coco["annotations"]:
        by_img[a["image_id"]].append(a)
    by_stream = defaultdict(list)
    for im in coco["images"]:
        by_stream[im.get("stream", "?")].append(im)

    idx = index_frames(args.frames_dirs)
    print(f"indexed {len(idx)} local frames")
    font = find_font(13)
    os.makedirs(args.out_dir, exist_ok=True)

    streams = args.streams or sorted(by_stream)
    for stream in streams:
        images = sorted(by_stream.get(stream, []), key=lambda im: im["file_name"])
        if not images:
            print(f"  {stream}: no images, skipping")
            continue
        # Spread picks across the stream (first, middle, last, evenly).
        n = min(args.per_stream, len(images))
        picks = [images[int(i * (len(images) - 1) / max(n - 1, 1))]
                 for i in range(n)] if n > 1 else [images[0]]
        tiles = []
        missing = 0
        for im in picks:
            path = idx.get(im["file_name"])
            if not path:
                missing += 1
                continue
            tiles.append(draw_frame(path, by_img.get(im["id"], []), font))
        if not tiles:
            print(f"  {stream}: no local frames found ({missing} missing)")
            continue
        rows = (len(tiles) + COLS - 1) // COLS
        sheet = Image.new("RGB", (COLS * TILE_W, rows * TILE_H), (20, 20, 20))
        for k, t in enumerate(tiles):
            sheet.paste(t, ((k % COLS) * TILE_W, (k // COLS) * TILE_H))
        tag = f"-{args.tag}" if args.tag else ""
        out = os.path.join(args.out_dir, f"eye-run6-{stream}{tag}.jpg")
        sheet.save(out, quality=88)
        print(f"  {stream}: {len(tiles)} frames -> {out}"
              + (f" ({missing} missing)" if missing else ""))


if __name__ == "__main__":
    main()
