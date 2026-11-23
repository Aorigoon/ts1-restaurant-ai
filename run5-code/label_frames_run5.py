#!/usr/bin/env python3
"""TS1 RUN-5 teacher labeling — Grounding DINO-tiny on run-5 raw frames (Kaggle T4).

Runs IDEA-Research/grounding-dino-tiny (Apache-2.0) in THREE separate passes,
one per class, each prompt with a trailing " . " (transformers drops the last
phrase's label span without it — verified in the teacher check).
  dining table .  -> COCO 67
  chair .         -> COCO 62
  person .        -> COCO 1

Dense scenes (Marunuma): the table pass ALSO runs on 2x2 overlapping crops
(60% size, 20% overlap) and boxes are mapped back — full-frame table recall
there was only ~25% in the check. Crops run for the table pass only (quota).

Threshold 0.15 (recall-first; verification is a separate next step).
Same-class boxes deduped at IoU > 0.5 (keep higher score), across full-frame
and crop passes. Output is COCO-format JSON matching train.py's loader
(categories person=1, chair=62, dining table=67; extra "score" key per
annotation for verification filtering).

Periodic checkpointing: COCO JSON is rewritten every 100 frames, so a
timeout still leaves partial labels. Soft time guard: slicing switches off
after 20 min elapsed.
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
PASSES = [("dining table .", 67, "dining table"),
          ("chair .", 62, "chair"),
          ("person .", 1, "person")]
THRESH = 0.15
IOU_DEDUPE = 0.5
SLICE_STREAMS = {"marunuma", "banyan", "snooks", "sharkys", "foodhaus_bl"}  # dense scenes only (run 5)
SLICE_CUTOFF_MIN = 240  # run 5: 2,613 frames, slicing stays on (dense streams are alphabetical-late)
CHECKPOINT_EVERY = 100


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


def crop_origins(w, h):
    """2x2 crops, 60% size each dim (20% overlap). Returns (x0, y0, cw, ch)."""
    cw, ch = int(w * 0.6), int(h * 0.6)
    return [(x, y, cw, ch) for x in (0, w - cw) for y in (0, h - ch)]


class Teacher:
    def __init__(self, device):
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
        det = self.processor.post_process_grounded_object_detection(
            outputs, input_ids=inputs["input_ids"],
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
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, "| cuda:", torch.cuda.get_device_name(0)
          if torch.cuda.is_available() else "none", flush=True)
    teacher = Teacher(device)

    with open(args.manifest) as f:
        manifest = json.load(f)
    frames = sorted(os.listdir(args.frames_dir))
    frames = [f for f in frames if f.endswith(".jpg")]
    print(f"frames: {len(frames)}", flush=True)

    coco = {
        "info": {"description": "TS1 run5 teacher labels (Grounding DINO-tiny, "
                                "Apache-2.0). Raw — human verification pending.",
                 "teacher": MODEL_ID, "threshold": THRESH},
        "images": [],
        "annotations": [],
        "categories": [
            {"id": 1, "name": "person"},
            {"id": 62, "name": "chair"},
            {"id": 67, "name": "dining table"},
        ],
    }
    stats = {"frames": 0, "per_stream": {}, "per_class": {},
             "sliced_frames": 0}
    ann_id = 0
    t_start = time.time()
    lat = []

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
        per_class = {67: [], 62: [], 1: []}
        do_slice = (stream in SLICE_STREAMS
                    and (time.time() - t_start) < SLICE_CUTOFF_MIN * 60)
        for prompt, cat_id, _name in PASSES:
            t0 = time.time()
            boxes = teacher.detect(image, prompt)
            per_class[cat_id].extend(boxes)
            if do_slice and cat_id == 67:
                for (x0, y0, cw, ch) in crop_origins(w, h):
                    crop = image.crop((x0, y0, x0 + cw, y0 + ch))
                    for (b, s) in teacher.detect(crop, prompt):
                        per_class[cat_id].append(
                            ([b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0], s))
            lat.append(time.time() - t0)
        if do_slice:
            stats["sliced_frames"] += 1

        n_frame = 0
        for cat_id, boxes in per_class.items():
            for (b, s) in dedupe(boxes):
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
                  f"mean_pass={np.mean(lat):.2f}s", flush=True)
        if i % CHECKPOINT_EVERY == 0:
            with open(args.out, "w") as f:
                json.dump(coco, f)
            print(f"  checkpoint saved ({i} frames)", flush=True)

    with open(args.out, "w") as f:
        json.dump(coco, f)
    stats["elapsed_min"] = round((time.time() - t_start) / 60, 1)
    stats["total_boxes"] = len(coco["annotations"])
    stats["mean_pass_s"] = round(float(np.mean(lat)), 2) if lat else 0
    with open(args.stats_out, "w") as f:
        json.dump(stats, f, indent=1)
    print("STATS:", json.dumps(stats, indent=1), flush=True)
    print(f"saved {args.out} ({len(coco['annotations'])} annotations)")


if __name__ == "__main__":
    main()
