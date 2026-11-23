#!/usr/bin/env python3
"""Run-5 retest step 2: occupancy-overlay demos from OUR run-5 model's
own detections (not teacher labels), using render_occupancy.annotate().

Reads live_results.json to pick frames, then renders:
- Supladoz t=0 @0.2: occupancy overlay (expect FREE tables if caught).
- Lyn's first frame with a table @0.2: occupancy overlay — checks
  whether the counter FP survived 512 training.
- Lyn's first frame with a chair @0.2 (if any): annotated boxes,
  eye-check whether the new chair detections are real.
- Marunuma first frame with a table @0.2 (if any): annotated boxes.

Also copies the best annotated live frames into demo/ with clear
names (rendered by run5_retest.py already).

Usage: ../../.venv/bin/python render_demos.py
"""
import json
import os
import shutil
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
FT = os.path.dirname(HERE)
ROOT = os.path.dirname(FT)
LIVE_DIR = os.path.join(FT, "live-restaurant")
OCC_DIR = os.path.join(FT, "occupancy-demo")
sys.path.insert(0, FT)
sys.path.insert(0, OCC_DIR)
sys.path.insert(0, ROOT)

import footage_test  # noqa: E402
from render_occupancy import annotate as occ_annotate  # noqa: E402

RUN5_CKPT = os.path.join(ROOT, "run5/train-output/checkpoints-run5/best.pt")
DEMO_DIR = os.path.join(HERE, "demo")


def get_frame(clip_path, t_sec):
    cap = cv2.VideoCapture(clip_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t_sec * fps)))
    ok, frame = cap.read()
    cap.release()
    assert ok, f"could not read t={t_sec} from {clip_path}"
    return frame


def detect_scaled(model, cfg, frame_bgr, thresh):
    """Detect at 0.05, filter to thresh, scale boxes to frame size.
    Returns (tables, chairs, persons) as xyxy lists in frame coords."""
    boxes, scores, labels = footage_test.detect(
        model, footage_test.preprocess(frame_bgr), cfg)
    keep = scores >= thresh
    boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
    h0, w0 = frame_bgr.shape[:2]
    sx, sy = w0 / footage_test.CFG["img_size"], h0 / footage_test.CFG["img_size"]
    out = {0: [], 1: [], 2: []}
    for b, s, l in zip(boxes, scores, labels):
        x1, y1, x2, y2 = (float(b[0] * sx), float(b[1] * sy),
                          float(b[2] * sx), float(b[3] * sy))
        out[int(l)].append((x1, y1, x2, y2))
    return out[2], out[1], out[0]  # tables, chairs, persons


def occ_demo(model, cfg, clip, t_sec, thresh, out_name, title):
    path = os.path.join(LIVE_DIR, "clips", clip)
    frame = get_frame(path, t_sec)
    tmp = os.path.join(DEMO_DIR, "_tmp_frame.jpg")
    cv2.imwrite(tmp, frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    tables, chairs, persons = detect_scaled(model, cfg, frame, thresh)
    canvas, n, nb = occ_annotate(tmp, tables, chairs, persons, title)
    out = os.path.join(DEMO_DIR, out_name)
    canvas.save(out, quality=90)
    print(f"{out_name}: {n} tables, {nb} BOOKED, {n - nb} FREE, "
          f"{len(persons)} persons, {len(chairs)} chairs")
    os.remove(tmp)
    return out


def first_frame_with(live, clip_sub, key, min_n=1):
    clip = next((c for c in live["clips"] if clip_sub in c["clip"]), None)
    if clip is None:
        return None
    for f in clip["frames"]:
        if f.get(key, 0) >= min_n:
            return f["t"]
    return None


def main():
    os.makedirs(DEMO_DIR, exist_ok=True)
    footage_test.CKPT = RUN5_CKPT
    footage_test.CFG["img_size"] = 512  # native training size
    cfg = dict(footage_test.CFG)
    cfg["score_thresh"] = 0.05
    model = footage_test.load_model()
    live = json.load(open(os.path.join(HERE, "live_results.json")))

    occ_demo(model, cfg, "supladoz_restobar_davao.mp4", 0.0, 0.2,
             "demo_occ_supladoz_t000.jpg",
             "Supladoz Restobar (live) — OUR run-5 model (512)")

    t_lyns = first_frame_with(live, "lyns", "tables@0.2")
    if t_lyns is not None:
        occ_demo(model, cfg, "lyns_food_haus_davao.mp4", t_lyns, 0.2,
                 f"demo_occ_lyns_t{int(t_lyns):03d}.jpg",
                 "Lyn's Food Haus (live) — OUR run-5 model (512)")
    else:
        print("[lyns] no table @0.2 in any frame — no occupancy demo")

    t_chair = first_frame_with(live, "lyns", "chairs@0.2")
    if t_chair is not None:
        path = os.path.join(LIVE_DIR, "clips",
                            "lyns_food_haus_davao.mp4")
        frame = get_frame(path, t_chair)
        boxes, scores, labels = footage_test.detect(
            model, footage_test.preprocess(frame), cfg)
        keep = scores >= 0.2
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        persons = boxes[labels == 0]
        tables = boxes[labels == 2]
        statuses = [footage_test.table_occupied(tb, persons)
                    for tb in tables]
        ann = footage_test.annotate(frame, boxes, scores, labels, statuses)
        out = os.path.join(DEMO_DIR,
                           f"chair_check_lyns_t{int(t_chair):03d}.jpg")
        cv2.imwrite(out, cv2.cvtColor(ann, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"chair check frame: t={t_chair}s -> {os.path.basename(out)}")
    else:
        print("[lyns] no chair @0.2 in any frame")

    # Copy the best annotated live frames with clear names.
    copies = []
    for clip_sub, base in (("supladoz", "supladoz"),
                           ("lyns", "lyns"), ("marunuma", "marunuma")):
        t = first_frame_with(live, clip_sub, "tables@0.2")
        if t is not None:
            import glob
            pat = os.path.join(
                HERE, "annotated-live",
                f"*{clip_sub}*t{int(t):03d}s_th02.jpg")
            hits = glob.glob(pat)
            if hits:
                dst = f"demo_{base}_first_table_t{int(t):03d}.jpg"
                shutil.copy(hits[0], os.path.join(DEMO_DIR, dst))
                print(f"copied {dst}")
    print("[done] demo frames in", DEMO_DIR)


if __name__ == "__main__":
    main()
