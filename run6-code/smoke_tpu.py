#!/usr/bin/env python3
"""TS1 RUN-6 TPU smoke test — does Grounding DINO-tiny run on Kaggle TPU/XLA?

Loads IDEA-Research/grounding-dino-tiny on the XLA device and runs the
TABLE pass ("dining table .", threshold 0.15) on ~5 Marunuma frames:
  1. warmup: 1 full-frame detection (includes XLA compile time)
  2. full-frame pass on N frames (timed each)
  3. 2x2 @ 60% tiles on the same N frames (timed per tile)
  4. 3x3 @ 50% tiles on 2 frames (timed per tile) — the run-6 table grid
  5. higher-res probe: 1 full-frame detection at shortest_edge 1200
     (try/except — informs the higher-teacher-resolution option)

Prints per-frame box counts (full vs sliced) and latencies, writes a
JSON summary, and prints a VIABLE / NOT VIABLE verdict:
  VIABLE = no errors + boxes found + mean detection < 3s.
Deformable attention may fail on XLA — that is what this test finds out.
"""
import argparse
import inspect
import json
import time

import torch
import torch_xla.core.xla_model as xm
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

MODEL_ID = "IDEA-Research/grounding-dino-tiny"
PROMPT = "dining table ."
THRESH = 0.15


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
    boxes = sorted(boxes, key=lambda b: -b[1])
    kept = []
    for b in boxes:
        if all(iou(b[0], k[0]) <= 0.5 for k in kept):
            kept.append(b)
    return kept


def tile_origins(w, h, grid, frac):
    cw, ch = int(round(w * frac)), int(round(h * frac))
    if grid <= 1:
        return [(0, 0, cw, ch)]
    sx = (w - cw) / (grid - 1)
    sy = (h - ch) / (grid - 1)
    return [(int(round(i * sx)), int(round(j * sy)), cw, ch)
            for i in range(grid) for j in range(grid)]


class Teacher:
    def __init__(self):
        print(f"loading {MODEL_ID} on XLA ...", flush=True)
        t0 = time.time()
        self.device = xm.xla_device()
        print("xla device:", self.device, flush=True)
        self.processor = AutoProcessor.from_pretrained(MODEL_ID)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            MODEL_ID, torch_dtype=torch.float32).to(self.device)
        self.model.eval()
        sig = inspect.signature(
            self.processor.post_process_grounded_object_detection)
        self.thr_kw = ("threshold" if "threshold" in sig.parameters
                       else "box_threshold")
        print(f"model loaded in {time.time()-t0:.1f}s "
              f"(post-process kw: {self.thr_kw})", flush=True)

    def detect(self, image_pil, size=None):
        kw = {}
        if size is not None:
            kw["size"] = size
        inputs = self.processor(images=image_pil, text=PROMPT,
                                return_tensors="pt", **kw)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model(**inputs)
        xm.mark_step()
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
    ap.add_argument("--stream", default="marunuma")
    ap.add_argument("--n-frames", type=int, default=5)
    args = ap.parse_args()

    import os
    with open(args.manifest) as f:
        manifest = json.load(f)
    names = sorted(fn for fn, m in manifest.items()
                   if m.get("stream") == args.stream)
    assert names, f"no frames for stream {args.stream}"
    names = names[:args.n_frames]
    print(f"smoke frames ({args.stream}): {names}", flush=True)

    teacher = Teacher()
    summary = {"stream": args.stream, "frames": names, "model": MODEL_ID,
               "threshold": THRESH}
    errors = []

    # 1) warmup (includes XLA compile)
    img0 = Image.open(os.path.join(args.frames_dir, names[0])).convert("RGB")
    t0 = time.perf_counter()
    warm = teacher.detect(img0)
    warm_s = time.perf_counter() - t0
    print(f"[warmup] {names[0]}: {len(warm)} boxes in {warm_s:.1f}s "
          f"(includes XLA compile)", flush=True)
    summary["warmup_s"] = round(warm_s, 1)
    summary["warmup_boxes"] = len(warm)

    # 2) full-frame pass, timed
    full_lat, full_counts = [], {}
    full_boxes = {}
    for fn in names:
        img = Image.open(os.path.join(args.frames_dir, fn)).convert("RGB")
        t0 = time.perf_counter()
        boxes = teacher.detect(img)
        dt = time.perf_counter() - t0
        full_lat.append(dt)
        full_counts[fn] = len(dedupe(boxes))
        full_boxes[fn] = boxes
        print(f"[full] {fn}: {len(boxes)} raw -> {full_counts[fn]} kept "
              f"in {dt:.2f}s", flush=True)
    summary["full_mean_s"] = round(sum(full_lat) / len(full_lat), 2)
    summary["full_counts"] = full_counts

    # 3) 2x2 @ 60% tiles, timed per tile
    t22_lat, t22_counts, t22_only = [], {}, {}
    for fn in names:
        img = Image.open(os.path.join(args.frames_dir, fn)).convert("RGB")
        w, h = img.size
        pooled = list(full_boxes[fn])
        for (x0, y0, cw, ch) in tile_origins(w, h, 2, 0.6):
            crop = img.crop((x0, y0, x0 + cw, y0 + ch))
            t0 = time.perf_counter()
            tb = teacher.detect(crop)
            t22_lat.append(time.perf_counter() - t0)
            pooled.extend(([b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0], s)
                          for (b, s) in tb)
        kept_all = dedupe(pooled)
        kept_full = dedupe(full_boxes[fn])
        only = sum(1 for b in kept_all
                   if all(iou(b[0], k[0]) <= 0.5 for k in kept_full))
        t22_counts[fn] = len(kept_all)
        t22_only[fn] = only
        print(f"[2x2] {fn}: kept {len(kept_all)} "
              f"(full-only {len(kept_full)}, tile-only +{only})", flush=True)
    summary["tile2x2_mean_s"] = round(sum(t22_lat) / len(t22_lat), 2)
    summary["tile2x2_counts"] = t22_counts
    summary["tile2x2_only"] = t22_only

    # 4) 3x3 @ 50% tiles on 2 frames (the run-6 table grid)
    t33_lat, t33_counts, t33_only = [], {}, {}
    for fn in names[:2]:
        img = Image.open(os.path.join(args.frames_dir, fn)).convert("RGB")
        w, h = img.size
        pooled = list(full_boxes[fn])
        for (x0, y0, cw, ch) in tile_origins(w, h, 3, 0.5):
            crop = img.crop((x0, y0, x0 + cw, y0 + ch))
            t0 = time.perf_counter()
            tb = teacher.detect(crop)
            t33_lat.append(time.perf_counter() - t0)
            pooled.extend(([b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0], s)
                          for (b, s) in tb)
        kept_all = dedupe(pooled)
        kept_full = dedupe(full_boxes[fn])
        only = sum(1 for b in kept_all
                   if all(iou(b[0], k[0]) <= 0.5 for k in kept_full))
        t33_counts[fn] = len(kept_all)
        t33_only[fn] = only
        print(f"[3x3] {fn}: kept {len(kept_all)} "
              f"(full-only {len(kept_full)}, tile-only +{only})", flush=True)
    summary["tile3x3_mean_s"] = round(sum(t33_lat) / len(t33_lat), 2)
    summary["tile3x3_counts"] = t33_counts
    summary["tile3x3_only"] = t33_only

    # 5) higher-res probe (best effort)
    try:
        t0 = time.perf_counter()
        hi = teacher.detect(img0, size={"shortest_edge": 1200,
                                        "longest_edge": 2000})
        dt = time.perf_counter() - t0
        print(f"[hires] 1200px: {len(dedupe(hi))} kept in {dt:.2f}s "
              f"(full-frame was {full_counts[names[0]]} boxes)", flush=True)
        summary["hires"] = {"ok": True, "seconds": round(dt, 2),
                            "kept": len(dedupe(hi)),
                            "full_kept": full_counts[names[0]]}
    except Exception as e:
        print(f"[hires] FAILED: {type(e).__name__}: {e}", flush=True)
        summary["hires"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}

    # Verdict
    total_full = sum(full_counts.values())
    total_2x2 = sum(t22_counts.values())
    mean_det = max(summary["full_mean_s"], summary["tile2x2_mean_s"])
    viable = (total_full > 0 and total_2x2 >= total_full and mean_det < 3.0
              and not errors)
    summary["verdict"] = "VIABLE" if viable else "NOT VIABLE"
    summary["total_full_boxes"] = total_full
    summary["total_2x2_boxes"] = total_2x2
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=1)
    print("SMOKE SUMMARY:", json.dumps(summary, indent=1), flush=True)
    print(f"*** TPU SMOKE VERDICT: {summary['verdict']} ***", flush=True)


if __name__ == "__main__":
    main()
