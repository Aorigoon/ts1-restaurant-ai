#!/usr/bin/env python3
"""Occupancy demo renders for Zain: per-table BOOKED/FREE verdicts.

Rules (same as chair_occupancy.py, plus a direct fallback):
- Chair -> table: chair box touches the table box expanded 25%.
- Seated: a person box covering >=20% of a linked chair -> BOOKED.
- Direct fallback (covers missing chairs): a person box overlapping
  the table box expanded 25% -> BOOKED.
- Else FREE.
TableMate has no chair class, so it uses the direct rule only.

Outputs (this dir):
  demo_tablemate_valid_0827.jpg, demo_tablemate_test_0827.jpg,
  demo_sisig_f021.jpg, demo_sisig_f007.jpg,
  video_frames/ + sisig_1845_occupancy.mp4 (40 frames @2fps = 20s).
"""
import json
import os
import subprocess

from PIL import Image, ImageDraw, ImageFont

BASE = os.path.expanduser("~/workspace/restaurant-ai")
TL = os.path.join(BASE, "run3-data/teacher-labels")
TM = os.path.join(BASE, "run3-data")
HERE = os.path.dirname(os.path.abspath(__file__))

TABLE_MARGIN = 0.25   # chair -> table linking (validated rule)
DIRECT_MARGIN = 0.10  # person -> table direct rule: 25% was too loose
# in dense scenes (passers-by marked tables BOOKED); 10% keeps
# seated diners (their box touches the table edge) while dropping
# people just walking past. Verified by eye on demo frames.
SIT_OVERLAP = 0.20

BOOKED = (220, 30, 30)      # red
FREE = (0, 180, 70)         # green
PERSON = (40, 120, 255)     # blue
CHAIR_OCC = (255, 140, 0)   # orange
CHAIR_EMPTY = (120, 220, 120)


def font(size, bold=True):
    p = ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
         else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    return ImageFont.truetype(p, size) if os.path.exists(p) \
        else ImageFont.load_default()


def xywh_to_xyxy(b):
    x, y, w, h = b
    return (x, y, x + w, y + h)


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h)


def expand(b, m):
    x1, y1, x2, y2 = b
    w, h = x2 - x1, y2 - y1
    return (x1 - m * w, y1 - m * h, x2 + m * w, y2 + m * h)


def verdicts(tables, chairs, persons):
    """tables/chairs/persons: lists of xyxy boxes.
    Returns list of dicts: {box, booked, via} + chair states."""
    expanded = [expand(t, TABLE_MARGIN) for t in tables]
    chair_state = []  # (box, occupied, table_idx or -1)
    for cb in chairs:
        best_i, best_a = -1, 0.0
        for i, eb in enumerate(expanded):
            a = inter(cb, eb)
            if a > best_a:
                best_i, best_a = i, a
        occ = any(inter(pb, cb) / max(area(cb), 1e-6) >= SIT_OVERLAP
                  for pb in persons)
        chair_state.append((cb, occ, best_i))
    direct_exp = [expand(t, DIRECT_MARGIN) for t in tables]
    out = []
    for i, tb in enumerate(tables):
        via_chair = any(occ and ti == i for _, occ, ti in chair_state)
        via_direct = any(inter(pb, direct_exp[i]) > 0 for pb in persons)
        out.append({"box": tb,
                    "booked": via_chair or via_direct,
                    "via": ("chair" if via_chair else
                            "person-near" if via_direct else None)})
    return out, chair_state


def annotate(img_path, tables, chairs, persons, title):
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    recs, chair_state = verdicts(tables, chairs, persons)
    n_booked = sum(r["booked"] for r in recs)
    # Header bar.
    bar_h = 46
    canvas = Image.new("RGB", (w, h + bar_h), (15, 15, 15))
    canvas.paste(img, (0, bar_h))
    d = ImageDraw.Draw(canvas)
    header = (f"{title}  |  {len(recs)} tables: "
              f"{n_booked} BOOKED, {len(recs) - n_booked} FREE")
    size = 22
    while size > 12 and d.textlength(header, font=font(size)) > w - 28:
        size -= 1
    d.text((14, 10), header, fill=(255, 255, 255), font=font(size))
    d = ImageDraw.Draw(canvas)
    lw = max(3, w // 400)
    for pb in persons:
        x1, y1, x2, y2 = pb
        d.rectangle([x1, y1 + bar_h, x2, y2 + bar_h],
                    outline=PERSON, width=2)
    for cb, occ, _ in chair_state:
        x1, y1, x2, y2 = cb
        d.rectangle([x1, y1 + bar_h, x2, y2 + bar_h],
                    outline=CHAIR_OCC if occ else CHAIR_EMPTY, width=2)
    for i, r in enumerate(recs, 1):
        x1, y1, x2, y2 = r["box"]
        color = BOOKED if r["booked"] else FREE
        tag = f"T{i} {'BOOKED' if r['booked'] else 'FREE'}"
        d.rectangle([x1, y1 + bar_h, x2, y2 + bar_h],
                    outline=color, width=lw)
        f = font(20)
        tw = d.textlength(tag, font=f)
        d.rectangle([x1, y1 + bar_h - 26, x1 + tw + 8, y1 + bar_h],
                    fill=color)
        d.text((x1 + 4, y1 + bar_h - 25), tag, fill=(255, 255, 255),
               font=f)
    return canvas, len(recs), n_booked


def load_coco(path):
    with open(path) as f:
        return json.load(f)


def anns_for(coco, file_name):
    im = next(i for i in coco["images"] if i["file_name"] == file_name)
    anns = [a for a in coco["annotations"] if a["image_id"] == im["id"]]
    t = [xywh_to_xyxy(a["bbox"]) for a in anns
         if a["category_id"] == 67]
    c = [xywh_to_xyxy(a["bbox"]) for a in anns
         if a["category_id"] == 62]
    p = [xywh_to_xyxy(a["bbox"]) for a in anns
         if a["category_id"] == 1]
    return t, c, p


def main():
    os.makedirs(HERE, exist_ok=True)
    # --- TableMate stills (CCTV, 12 tables) ---
    tm_cases = [
        ("valid",
         "1_08-27-04-2_jpg.rf.78a224eacea6ac094ca3c595a3cfa96f.jpg",
         "demo_tablemate_valid_0827.jpg", "TableMate CCTV (food court)"),
        ("test",
         "1_08-27-04-3_jpg.rf.19afcb9d7c6140f0c90500f8bcc2ae14.jpg",
         "demo_tablemate_test_0827.jpg", "TableMate CCTV (food court)"),
    ]
    for split, fn, out_name, title in tm_cases:
        coco = load_coco(os.path.join(TM, "tablemate-ts1", f"{split}.json"))
        t, c, p = anns_for(coco, fn)
        img_path = os.path.join(TM, "roboflow/tablemate", split, fn)
        canvas, n, nb = annotate(img_path, t, c, p, title)
        canvas.save(os.path.join(HERE, out_name), quality=90)
        print(f"{out_name}: {n} tables, {nb} BOOKED, {n - nb} FREE, "
              f"{len(p)} persons")
    # --- Teacher dinner frames (live stream, Sisig Davao) ---
    coco = load_coco(os.path.join(TL, "labels_clean.json"))
    for fn, out_name in [
            ("sisig_20261116_1845pht_f021.jpg", "demo_sisig_f021.jpg"),
            ("sisig_20261116_1845pht_f007.jpg", "demo_sisig_f007.jpg")]:
        t, c, p = anns_for(coco, fn)
        img_path = os.path.join(TL, "frames", fn)
        canvas, n, nb = annotate(img_path, t, c, p,
                                 "Lyn's Sisig Davao (live stream)")
        canvas.save(os.path.join(HERE, out_name), quality=90)
        print(f"{out_name}: {n} tables, {nb} BOOKED, {n - nb} FREE, "
              f"{len(p)} persons, {len(c)} chairs")
    # --- Video: whole Sisig 18:45 clip, 40 frames @2fps ---
    vdir = os.path.join(HERE, "video_frames")
    os.makedirs(vdir, exist_ok=True)
    for k in range(1, 41):
        fn = f"sisig_20261116_1845pht_f{k:03d}.jpg"
        try:
            t, c, p = anns_for(coco, fn)
        except StopIteration:
            continue
        canvas, _, _ = annotate(os.path.join(TL, "frames", fn), t, c, p,
                                "Lyn's Sisig Davao (live stream)")
        canvas.save(os.path.join(vdir, f"f{k:03d}.jpg"), quality=88)
    out_mp4 = os.path.join(HERE, "sisig_1845_occupancy.mp4")
    subprocess.run(["ffmpeg", "-y", "-framerate", "2", "-i",
                    os.path.join(vdir, "f%03d.jpg"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-vf", "scale=1280:-2",
                    out_mp4], check=True,
                   capture_output=True)
    print(f"video: {out_mp4} ({os.path.getsize(out_mp4) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
