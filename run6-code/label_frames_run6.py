#!/usr/bin/env python3
"""TS1 RUN-6 teacher labeling — Grounding DINO-tiny, sliced on ALL streams.

Adapted from run5-code/label_frames_run5.py (run-5 files untouched).
Run 5 sliced ONLY the table pass, ONLY 5 dense streams, 2x2 @ 60% crops
(1.67x scale gain) — not enough: live distant-table recall stayed ~5%.

Run 6 changes (evidence in run6/labeling-REPORT.md):
  * Slicing on ALL streams, ALL THREE classes (non-sliced streams in run 5
    had 0.4-2.6 tables/frame vs 6-17 on sliced streams).
  * TABLE pass: 3x3 grid of 50% crops (2.0x scale gain; a 30px distant
    table becomes 60px in-tile). 25% frame overlap between tiles.
  * CHAIR + PERSON passes: 2x2 grid of 60% crops (same as run 5's table
    grid — these classes are bigger / less recall-critical).
  * Device flag: cuda | xla (Kaggle TPU) | cpu. XLA moves model outputs
    to CPU before post-processing (batched NMS / indexing have no XLA
    kernel) and calls xm.mark_step() after each forward.
  * Tile-only metric: boxes kept after dedupe that match NO full-frame
    box (IoU<=0.5) — the exact count slicing ADDED, per class/stream.

Kept from run 5: threshold 0.15 recall-first, 3 separate class passes
with trailing " . " in prompts, same-class dedupe IoU>0.5 across
full-frame + crops, checkpoint JSON every 100 frames, per-stream /
per-class stats. Output is COCO-format JSON matching train.py's loader
(categories person=1, chair=62, dining table=67; extra "score" key).
"""
import argparse
import inspect
import json
import os
import time

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

MODEL_ID = "IDEA-Research/grounding-dino-tiny"
PASSES = [("dining table .", 67, "table"),
          ("chair .", 62, "chair"),
          ("person .", 1, "person")]
THRESH = 0.15
IOU_DEDUPE = 0.5
CHECKPOINT_EVERY = 100
CLASS_NAMES = {67: "table", 62: "chair", 1: "person"}


def iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + bb - inter)


def dedupe(boxes):
    """boxes: list of (xyxy, score). Keep highest score per IoU>0.5 cluster."""
    boxes = sorted(boxes, key=lambda b: -b[1])
    kept = []
    for b in boxes:
        if all(iou(b[0], k[0]) <= IOU_DEDUPE for k in kept):
            kept.append(b)
    return kept


def tile_origins(w, h, grid, frac):
    """grid x grid tiles of frac size each dim, evenly spaced to cover the
    frame. grid=2, frac=0.6 reproduces run 5's 2x2 60% crops exactly.
    grid=3, frac=0.5 on 1280x720 -> 640x360 tiles at x in {0,320,640},
    y in {0,180,360} (25% frame overlap). Returns (x0, y0, cw, ch)."""
    cw, ch = int(round(w * frac)), int(round(h * frac))
    if grid <= 1:
        return [(0, 0, cw, ch)]
    step_x = (w - cw) / (grid - 1)
    step_y = (h - ch) / (grid - 1)
    return [(int(round(i * step_x)), int(round(j * step_y)), cw, ch)
            for i in range(grid) for j in range(grid)]


class Teacher:
    def __init__(self, device, use_xla=False):
        print(f"loading {MODEL_ID} ...", flush=True)
        t0 = time.time()
        self.processor = AutoProcessor.from_pretrained(MODEL_ID)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            # fp32, not fp16: the processor emits float32 pixel_values and
            # fp16 weights crash the first conv on Kaggle T4 +
            # transformers 5.x ("Input type (float) and bias type
            # (c10::Half) should be the same"). Tiny model, T4 has 15GB.
            MODEL_ID, torch_dtype=torch.float32).to(device)
        self.model.eval()
        self.device = device
        self.use_xla = use_xla
        self.xm = None
        if use_xla:
            import torch_xla.core.xla_model as xm
            self.xm = xm
        # transformers 5.x renamed box_threshold -> threshold; introspect.
        sig = inspect.signature(
            self.processor.post_process_grounded_object_detection)
        self.thr_kw = "threshold" if "threshold" in sig.parameters else "box_threshold"
        print(f"model loaded in {time.time()-t0:.1f}s "
              f"(post-process kw: {self.thr_kw})", flush=True)

    def detect(self, image_pil, prompt):
        inputs = self.processor(images=image_pil, text=prompt,
                                return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model(**inputs)
        if self.use_xla:
            # Force the lazy XLA graph to execute now (per-call timing +
            # avoids unbounded graph growth over thousands of calls).
            self.xm.mark_step()
            outputs = outputs.to("cpu")
        det = self.processor.post_process_grounded_object_detection(
            outputs, input_ids=inputs["input_ids"].detach().cpu(),
            target_sizes=torch.tensor([image_pil.size[::-1]]),
            **{self.thr_kw: THRESH, "text_threshold": THRESH})[0]
        return [(list(map(float, b)), float(s))
                for b, s in zip(det["boxes"], det["scores"])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats-out", required=True)
    ap.add_argument("--device", default="auto",
                    choices=["auto", "cuda", "xla", "cpu"],
                    help="auto: cuda if available else cpu")
    ap.add_argument("--table-grid", type=int, default=3)
    ap.add_argument("--table-frac", type=float, default=0.5)
    ap.add_argument("--other-grid", type=int, default=2)
    ap.add_argument("--other-frac", type=float, default=0.6)
    ap.add_argument("--slice-classes", default="table,chair,person",
                    help="comma list of classes to slice (subset of "
                    "table,chair,person)")
    ap.add_argument("--limit-frames", type=int, default=0,
                    help="0 = all frames")
    ap.add_argument("--slice-cutoff-min", type=float, default=650,
                    help="safety valve: slicing switches off after this "
                    "many elapsed minutes so the kernel still finishes "
                    "inside Kaggle's 12h limit")
    args = ap.parse_args()

    slice_classes = {c.strip() for c in args.slice_classes.split(",") if c.strip()}
    slice_cfg = {67: (args.table_grid, args.table_frac),
                 62: (args.other_grid, args.other_frac),
                 1: (args.other_grid, args.other_frac)}
    print(f"slice config: table {args.table_grid}x{args.table_grid}@{args.table_frac}, "
          f"chair/person {args.other_grid}x{args.other_grid}@{args.other_frac}, "
          f"sliced classes={sorted(slice_classes)}", flush=True)

    use_xla = False
    if args.device == "xla":
        import torch_xla.core.xla_model as xm
        device = xm.xla_device()
        use_xla = True
        print("device: xla", device, flush=True)
    elif args.device == "cuda" or (args.device == "auto"
                                   and torch.cuda.is_available()):
        device = "cuda"
        print("device: cuda |", torch.cuda.get_device_name(0), flush=True)
    else:
        device = "cpu"
        print("device: cpu", flush=True)
    teacher = Teacher(device, use_xla=use_xla)

    with open(args.manifest) as f:
        manifest = json.load(f)
    frames = sorted(f for f in os.listdir(args.frames_dir)
                    if f.endswith(".jpg"))
    if args.limit_frames:
        frames = frames[:args.limit_frames]
    print(f"frames: {len(frames)}", flush=True)

    coco = {
        "info": {"description": "TS1 run6 teacher labels (Grounding DINO-tiny, "
                                "Apache-2.0). Sliced on all streams: table "
                                "3x3@50%, chair/person 2x2@60%. "
                                "Raw — human verification pending.",
                 "teacher": MODEL_ID, "threshold": THRESH,
                 "slice_config": {
                     "table": {"grid": args.table_grid,
                               "frac": args.table_frac},
                     "chair": {"grid": args.other_grid,
                               "frac": args.other_frac},
                     "person": {"grid": args.other_grid,
                                "frac": args.other_frac},
                     "sliced_classes": sorted(slice_classes)}},
        "images": [],
        "annotations": [],
        "categories": [
            {"id": 1, "name": "person"},
            {"id": 62, "name": "chair"},
            {"id": 67, "name": "dining table"},
        ],
    }
    stats = {"frames": 0, "per_stream": {}, "per_class": {},
             "sliced_frames": 0, "tile_only": {}, "tile_only_per_stream": {},
             "slice_config": coco["info"]["slice_config"]}
    ann_id = 0
    t_start = time.time()
    lat_full, lat_tile = [], []

    for i, fname in enumerate(frames, 1):
        path = os.path.join(args.frames_dir, fname)
        try:
            image = Image.open(path).convert("RGB")
        except Exception as e:
            print(f"WARN: cannot read {fname} ({e}), skipping", flush=True)
            continue
        w, h = image.size
        stream = manifest.get(fname, {}).get("stream", "unknown")
        img_id = i
        coco["images"].append({"id": img_id, "file_name": fname,
                               "width": w, "height": h,
                               "stream": stream})
        slicing_on = (time.time() - t_start) < args.slice_cutoff_min * 60
        per_class = {67: [], 62: [], 1: []}
        full_only = {67: [], 62: [], 1: []}
        for prompt, cat_id, name in PASSES:
            t0 = time.time()
            boxes = teacher.detect(image, prompt)
            lat_full.append(time.time() - t0)
            full_only[cat_id] = boxes
            per_class[cat_id].extend(boxes)
            if slicing_on and name in slice_classes:
                grid, frac = slice_cfg[cat_id]
                for (x0, y0, cw, ch) in tile_origins(w, h, grid, frac):
                    crop = image.crop((x0, y0, x0 + cw, y0 + ch))
                    t1 = time.time()
                    for (b, s) in teacher.detect(crop, prompt):
                        per_class[cat_id].append(
                            ([b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0], s))
                    lat_tile.append(time.time() - t1)
        if slicing_on:
            stats["sliced_frames"] += 1

        n_frame = 0
        for cat_id, boxes in per_class.items():
            kept_all = dedupe(boxes)
            kept_full = dedupe(full_only[cat_id])
            # Tile-only: kept boxes matching NO full-frame box (IoU<=0.5).
            n_tile_only = sum(
                1 for b in kept_all
                if all(iou(b[0], k[0]) <= IOU_DEDUPE for k in kept_full))
            cname = CLASS_NAMES[cat_id]
            stats["tile_only"][cname] = \
                stats["tile_only"].get(cname, 0) + n_tile_only
            st_to = stats["tile_only_per_stream"].setdefault(stream, {})
            st_to[cname] = st_to.get(cname, 0) + n_tile_only
            for (b, s) in kept_all:
                x1, y1, x2, y2 = b
                x1 = max(0.0, min(float(x1), w - 1))
                y1 = max(0.0, min(float(y1), h - 1))
                x2 = max(0.0, min(float(x2), w))
                y2 = max(0.0, min(float(y2), h))
                bw, bh = x2 - x1, y2 - y1
                if bw < 2 or bh < 2:
                    continue
                ann_id += 1
                coco["annotations"].append({
                    "id": ann_id, "image_id": img_id, "category_id": cat_id,
                    "bbox": [round(x1, 1), round(y1, 1), round(bw, 1),
                             round(bh, 1)],
                    "area": round(bw * bh, 1), "iscrowd": 0,
                    "score": round(s, 3),
                })
                n_frame += 1
                stats["per_class"][str(cat_id)] = \
                    stats["per_class"].get(str(cat_id), 0) + 1
        st = stats["per_stream"].setdefault(stream, {"frames": 0, "boxes": 0})
        st["frames"] += 1
        st["boxes"] += n_frame
        stats["frames"] += 1

        if i % 50 == 0 or i == len(frames):
            el = time.time() - t_start
            print(f"[{i}/{len(frames)}] {fname} stream={stream} "
                  f"boxes={n_frame} elapsed={el/60:.1f}m "
                  f"mean_full={np.mean(lat_full):.2f}s "
                  f"mean_tile={np.mean(lat_tile) if lat_tile else 0:.2f}s "
                  f"tile_only={stats['tile_only']}", flush=True)
        if i % CHECKPOINT_EVERY == 0:
            with open(args.out, "w") as f:
                json.dump(coco, f)
            print(f"  checkpoint saved ({i} frames)", flush=True)

    with open(args.out, "w") as f:
        json.dump(coco, f)
    stats["elapsed_min"] = round((time.time() - t_start) / 60, 1)
    stats["total_boxes"] = len(coco["annotations"])
    stats["mean_full_s"] = round(float(np.mean(lat_full)), 2) if lat_full else 0
    stats["mean_tile_s"] = round(float(np.mean(lat_tile)), 2) if lat_tile else 0
    with open(args.stats_out, "w") as f:
        json.dump(stats, f, indent=1)
    print("STATS:", json.dumps(stats, indent=1), flush=True)
    print(f"saved {args.out} ({len(coco['annotations'])} annotations)")


if __name__ == "__main__":
    main()
