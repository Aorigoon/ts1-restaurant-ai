#!/usr/bin/env python3
"""TS1 run-3 inference follow-up: 512x512 input vs 2x2 sliced inference
on the SAME 180 live-restaurant frames as the run-3 retest.

Question: do distant wide-view tables appear when the model sees more
pixels per table? Full-frame 320 baseline (RESULTS.md): 2 true tables
(Supladoz foreground only), ~2/89 distinct tables; distant tables 0
because 320x320 resize shrinks them to ~10x8 px.

Methods (both CPU-only, best.pt, decode @0.05, filter @0.2):
  (1) 512: whole frame stretched to 512x512 (FCOS is fully
      convolutional; cfg copy with img_size=512 so decode clamps right).
  (2) sliced: 2x2 tiles of the 1280x720 frame with 20% overlap, each
      tile stretched to 320x320, boxes mapped back to full-frame coords
      and merged with per-class batched NMS (IoU 0.5).

Counts use the same rules as live_restaurant_test.py (occupancy =
person touching table box expanded 25%). All outputs under this dir;
run-2 files untouched.

Usage: ../../.venv/bin/python inference_512_slice.py
Outputs: inference_512_slice_results.json,
         annotated-512/*.jpg, annotated-sliced/*.jpg
"""
import json
import os
import statistics
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision.ops import batched_nms

HERE = os.path.dirname(os.path.abspath(__file__))
FT = os.path.dirname(HERE)
LIVE_DIR = os.path.join(FT, "live-restaurant")
ROOT = os.path.dirname(FT)
sys.path.insert(0, FT)
sys.path.insert(0, ROOT)
from footage_test import (BOX_COLORS, CLASSES, CFG, TableDetector,  # noqa: E402
                          pick_annotated, table_occupied)
from train import decode_detections  # noqa: E402

torch.set_num_threads(2)

RUN3_CKPT = os.path.join(ROOT, "kaggle-run3-gpu/checkpoints-gpu/best.pt")
CLIPS_DIR = os.path.join(LIVE_DIR, "clips")
CLIPS = ["marunuma_restaurant_japan.mp4", "lyns_food_haus_davao.mp4",
         "supladoz_restobar_davao.mp4"]
THRESH = 0.2
OVERLAP = 0.20          # sliced: tile overlap as fraction of tile size
MERGE_IOU = 0.5         # sliced: cross-tile NMS IoU threshold


def load_model():
    model = TableDetector(num_classes=len(CLASSES),
                          fpn_width=CFG["fpn_width"])
    ckpt = torch.load(RUN3_CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"[model] best.pt epoch {ckpt['epoch']} "
          f"best val mAP@0.5 {ckpt['best_map']:.3f}")
    return model


def preprocess(frame_bgr, size):
    """Same as footage_test.preprocess but at a given square size."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb).resize((size, size), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


@torch.no_grad()
def detect(model, tensor, cfg):
    """Boxes/scores/labels in the INPUT-square coordinate space."""
    cls_out, reg_out, ctr_out = model(tensor.unsqueeze(0))
    det = decode_detections(cls_out, reg_out, ctr_out, model, cfg)[0]
    return (det["boxes"].numpy(), det["scores"].numpy(),
            det["labels"].numpy())


def to_orig(boxes, size, w0, h0):
    """Square-input coords -> original-frame coords."""
    if len(boxes) == 0:
        return boxes
    out = boxes.astype(np.float64).copy()
    out[:, [0, 2]] *= w0 / size
    out[:, [1, 3]] *= h0 / size
    return out


def run_512(model, cfg512, frame):
    """Whole frame at 512x512. Returns boxes in ORIGINAL coords."""
    boxes, scores, labels = detect(model, preprocess(frame, 512), cfg512)
    h0, w0 = frame.shape[:2]
    return to_orig(boxes, 512, w0, h0), scores, labels


def tiles_2x2(w0, h0):
    """2x2 tiles with OVERLAP fraction overlap. Returns (x1,y1,x2,y2)."""
    tw = int(round(w0 / (2 - OVERLAP)))
    th = int(round(h0 / (2 - OVERLAP)))
    xs = [0, w0 - tw]
    ys = [0, h0 - th]
    return [(x, y, x + tw, y + th) for y in ys for x in xs]


def run_sliced(model, cfg320, frame):
    """2x2 tiles at 320 each, merged with cross-tile NMS.
    Returns boxes in ORIGINAL coords."""
    h0, w0 = frame.shape[:2]
    all_b, all_s, all_l = [], [], []
    for (x1, y1, x2, y2) in tiles_2x2(w0, h0):
        tile = frame[y1:y2, x1:x2]
        boxes, scores, labels = detect(model, preprocess(tile, 320), cfg320)
        if len(boxes) == 0:
            continue
        # tile-square coords -> tile-pixel coords -> full-frame coords
        tw, th = x2 - x1, y2 - y1
        b = to_orig(boxes, 320, tw, th)
        b[:, [0, 2]] += x1
        b[:, [1, 3]] += y1
        all_b.append(b)
        all_s.append(scores)
        all_l.append(labels)
    if not all_b:
        return (np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=np.int64))
    boxes = np.concatenate(all_b)
    scores = np.concatenate(all_s)
    labels = np.concatenate(all_l)
    keep = batched_nms(torch.from_numpy(boxes).float(),
                       torch.from_numpy(scores).float(),
                       torch.from_numpy(labels), MERGE_IOU).numpy()
    return boxes[keep], scores[keep], labels[keep]


def annotate_orig(frame_bgr, boxes, scores, labels, statuses):
    """Draw boxes already in ORIGINAL-frame coords."""
    img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    table_i = 0
    for box, score, label in zip(boxes, scores, labels):
        name = CLASSES[int(label)]
        x1, y1, x2, y2 = box
        if name == "dining table":
            occ = statuses[table_i]
            table_i += 1
            color = (255, 140, 0) if occ else (40, 200, 80)
            text = f"table {'OCCUPIED' if occ else 'EMPTY'} {score:.2f}"
        else:
            color = BOX_COLORS[name]
            text = f"{name} {score:.2f}"
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        draw.text((x1 + 2, max(y1 - 14, 0)), text, fill=color)
    return np.asarray(img)


def empty_stats():
    return {"tables": 0, "occupied": 0, "empty": 0, "persons": 0,
            "chairs": 0, "frames_with_table": 0}


def run_method(model, cfg, clip, method):
    """Run one method over one clip at 1 fps. Returns stats + records."""
    path = os.path.join(CLIPS_DIR, clip)
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    stride = max(1, round(fps))
    stats = {"clip": clip, "method": method, "fps": round(fps, 2),
             "sampled": 0, "max_table_score": 0.0, "max_chair_score": 0.0,
             "counts@0.2": empty_stats(), "frames": [], "latency_ms": []}
    records = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            t = idx / fps
            t0 = time.perf_counter()
            if method == "512":
                boxes, scores, labels = run_512(model, cfg, frame)
            else:
                boxes, scores, labels = run_sliced(model, cfg, frame)
            stats["latency_ms"].append((time.perf_counter() - t0) * 1000)
            for cls, key in ((2, "max_table_score"),
                             (1, "max_chair_score")):
                cs = scores[labels == cls]
                if len(cs):
                    stats[key] = max(stats[key], round(float(cs.max()), 3))
            keep = scores >= THRESH
            b, s, l = boxes[keep], scores[keep], labels[keep]
            persons = b[l == 0]
            tables = b[l == 2]
            st = [table_occupied(tb, persons) for tb in tables]
            d = stats["counts@0.2"]
            d["tables"] += len(tables)
            d["occupied"] += sum(st)
            d["empty"] += len(st) - sum(st)
            d["persons"] += len(persons)
            d["chairs"] += int((l == 1).sum())
            d["frames_with_table"] += bool(len(tables))
            stats["sampled"] += 1
            stats["frames"].append({"t": round(t, 1),
                                   "tables": len(tables),
                                   "persons": len(persons),
                                   "chairs": int((l == 1).sum())})
            records.append({"t": round(t, 1), "frame": frame, "boxes": b,
                            "scores": s, "labels": l, "statuses": st,
                            "n_tables": len(tables)})
        idx += 1
    cap.release()
    lat = stats["latency_ms"]
    stats["latency"] = {"mean_ms": round(statistics.mean(lat), 1),
                        "median_ms": round(statistics.median(lat), 1),
                        "min_ms": round(min(lat), 1),
                        "max_ms": round(max(lat), 1),
                        "fps_equiv": round(1000 / statistics.mean(lat), 2)}
    del stats["latency_ms"]
    return stats, records


def save_annotated(records, annot_dir, clip, method):
    os.makedirs(annot_dir, exist_ok=True)
    names = []
    for f in pick_annotated(records):
        out = os.path.join(
            annot_dir, f"{clip[:-4]}_t{int(f['t']):03d}s_{method}.jpg")
        cv2.imwrite(out, cv2.cvtColor(annotate_orig(
            f["frame"], f["boxes"], f["scores"], f["labels"],
            f["statuses"]), cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 90])
        names.append(os.path.basename(out))
    return names


def main():
    cfg512 = dict(CFG)
    cfg512["img_size"] = 512
    cfg512["score_thresh"] = 0.05
    cfg320 = dict(CFG)
    cfg320["score_thresh"] = 0.05
    model = load_model()

    results = {"checkpoint": RUN3_CKPT, "score_thresh": THRESH,
               "decode_thresh": 0.05, "table_margin": 0.25,
               "slice": {"tiles": "2x2", "overlap": OVERLAP,
                         "tile_size": 320, "merge_iou": MERGE_IOU},
               "clips": []}
    for clip in CLIPS:
        for method, cfg in (("512", cfg512), ("sliced", cfg320)):
            print(f"=== {clip} [{method}] ===", flush=True)
            stats, records = run_method(model, cfg, clip, method)
            annot_dir = os.path.join(
                HERE, "annotated-512" if method == "512"
                else "annotated-sliced")
            stats["annotated"] = save_annotated(records, annot_dir, clip,
                                                method)
            d = stats["counts@0.2"]
            print(f"[{method}] {clip}: {stats['sampled']} frames, "
                  f"{d['tables']} tables ({d['occupied']} occ / "
                  f"{d['empty']} empty), {d['persons']} persons, "
                  f"{d['chairs']} chairs, frames w/ table "
                  f"{d['frames_with_table']}, max table "
                  f"{stats['max_table_score']}, latency mean "
                  f"{stats['latency']['mean_ms']} ms "
                  f"({stats['latency']['fps_equiv']} fps)", flush=True)
            results["clips"].append(stats)

    with open(os.path.join(HERE, "inference_512_slice_results.json"),
              "w") as f:
        json.dump(results, f, indent=2)
    print("[done] inference_512_slice_results.json + annotated frames",
          flush=True)


if __name__ == "__main__":
    main()
