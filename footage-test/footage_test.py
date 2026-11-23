#!/usr/bin/env python3
"""TS1 run 2 (best.pt, epoch 14) — real-footage test + latency + ONNX export.

Reuses the model + decode code from ../train.py (single source of truth);
this file only adds video sampling, the empty/occupied rule, annotation,
latency measurement and the ONNX export.

Usage:
    ../.venv/bin/python footage_test.py
Outputs (this dir): annotated/*.jpg, results.json, ts1_run2_best.onnx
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

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from train import (BOX_COLORS, CLASSES, CFG, TableDetector,  # noqa: E402
                   decode_detections)

CKPT = os.path.join(ROOT, "kaggle-run2/checkpoints-v2/best.pt")
FOOTAGE = os.path.join(ROOT, "test_footage")
CLIPS = ["nyc_outdoor_dining_street_1.mp4", "nyc_outdoor_dining_street_2.mp4",
         "nyc_outdoor_dining_closeup.mp4", "la_empty_patio_tables.mp4"]
ANNOT_DIR = os.path.join(HERE, "annotated")
ONNX_PATH = os.path.join(HERE, "ts1_run2_best.onnx")

SCORE_THRESH = 0.3   # 0.05 (train.py default) is far too noisy on video
TABLE_MARGIN = 0.25  # occupancy rule: expand table box 25% each side
N_ANNOTATED = 3      # annotated frames saved per clip
BENCH_WARMUP = 10
BENCH_ITERS = 60


def load_model():
    model = TableDetector(num_classes=len(CLASSES),
                          fpn_width=CFG["fpn_width"])
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"])  # strict: any mismatch errors
    model.eval()
    print(f"[model] best.pt epoch {ckpt['epoch']} "
          f"best val mAP@0.5 {ckpt['best_map']:.3f}")
    return model


def preprocess(frame_bgr):
    """Same preprocessing as training: stretch to 320x320, /255, CHW."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb).resize((CFG["img_size"], CFG["img_size"]),
                                      Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


@torch.no_grad()
def _forward_nograd(model, tensor):
    return model(tensor.unsqueeze(0))


@torch.no_grad()
def detect(model, tensor, cfg):
    """Decode at cfg['score_thresh']; caller filters to the official
    threshold. Decoding once at 0.05 then filtering to >=0.3 gives the
    same boxes as decoding at 0.3 (NMS keeps highest first), and the
    unfiltered scores show how close a missed class came."""
    cls_out, reg_out, ctr_out = model(tensor.unsqueeze(0))
    det = decode_detections(cls_out, reg_out, ctr_out, model, cfg)[0]
    return (det["boxes"].numpy(), det["scores"].numpy(),
            det["labels"].numpy())


def table_occupied(table_box, person_boxes, margin=TABLE_MARGIN):
    """Occupied if any person box touches the table box expanded by
    `margin` (fraction of table w/h) on every side. A seated diner's box
    rarely overlaps the table itself, it sits right next to it."""
    x1, y1, x2, y2 = table_box
    w, h = x2 - x1, y2 - y1
    ex1, ey1 = x1 - margin * w, y1 - margin * h
    ex2, ey2 = x2 + margin * w, y2 + margin * h
    for p in person_boxes:
        if p[0] < ex2 and p[2] > ex1 and p[1] < ey2 and p[3] > ey1:
            return True
    return False


def annotate(frame_bgr, boxes, scores, labels, statuses):
    """Draw detections on the original-resolution frame. Table boxes get
    an EMPTY (green) / OCCUPIED (orange) tag; other classes keep their
    train.py colours."""
    h0, w0 = frame_bgr.shape[:2]
    sx, sy = w0 / CFG["img_size"], h0 / CFG["img_size"]
    img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    table_i = 0
    for box, score, label in zip(boxes, scores, labels):
        name = CLASSES[int(label)]
        x1, y1, x2, y2 = box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy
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


def pick_annotated(frames):
    """Up to N_ANNOTATED frames per clip: prefer frames with tables,
    spread >=5 s apart; fill with evenly spaced frames if short."""
    with_tables = [f for f in frames if f["n_tables"] > 0]
    with_tables.sort(key=lambda f: (-f["n_tables"], f["t"]))
    picks, picked_t = [], []
    for f in with_tables:
        if all(abs(f["t"] - t) >= 5 for t in picked_t):
            picks.append(f)
            picked_t.append(f["t"])
        if len(picks) == N_ANNOTATED:
            break
    if len(picks) < N_ANNOTATED:  # fill with evenly spaced sampled frames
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
    frames, stats = [], {"clip": clip, "fps": round(fps, 2),
                         "sampled": 0, "tables": 0, "occupied": 0,
                         "empty": 0, "persons": 0, "chairs": 0,
                         "frames_with_table": 0,
                         "max_table_score": 0.0, "max_chair_score": 0.0}
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            t = idx / fps
            # Decode at 0.05 for diagnostics, then filter to the
            # official 0.3 threshold for all reported counts.
            boxes, scores, labels = detect(model, preprocess(frame), cfg)
            for cls, key in ((2, "max_table_score"),
                             (1, "max_chair_score")):
                cls_scores = scores[labels == cls]
                if len(cls_scores):
                    stats[key] = max(stats[key], round(float(
                        cls_scores.max()), 3))
            keep = scores >= SCORE_THRESH
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
            persons = boxes[labels == 0]
            tables = boxes[labels == 2]
            statuses = [table_occupied(tb, persons) for tb in tables]
            stats["sampled"] += 1
            stats["tables"] += len(tables)
            stats["occupied"] += sum(statuses)
            stats["empty"] += len(statuses) - sum(statuses)
            stats["persons"] += len(persons)
            stats["chairs"] += int((labels == 1).sum())
            stats["frames_with_table"] += bool(len(tables))
            frames.append({"t": round(t, 1), "frame": frame,
                           "boxes": boxes, "scores": scores,
                           "labels": labels, "statuses": statuses,
                           "n_tables": len(tables)})
        idx += 1
    cap.release()
    for f in pick_annotated(frames):
        out = os.path.join(ANNOT_DIR,
                           f"{clip[:-4]}_t{int(f['t']):03d}s.jpg")
        cv2.imwrite(out, cv2.cvtColor(
            annotate(f["frame"], f["boxes"], f["scores"], f["labels"],
                     f["statuses"]), cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 90])
        f["annotated"] = os.path.basename(out)
    for f in frames:  # frames are big; keep only numbers in results.json
        del f["frame"]
        f["boxes"] = f["boxes"].tolist()
        f["scores"] = [round(float(s), 3) for s in f["scores"]]
        f["labels"] = [CLASSES[int(l)] for l in f["labels"]]
    stats["frames"] = frames
    print(f"[clip] {clip}: {stats['sampled']} frames, "
          f"{stats['tables']} tables ({stats['occupied']} occ / "
          f"{stats['empty']} empty), {stats['persons']} persons, "
          f"{stats['chairs']} chairs", flush=True)
    return stats


def bench(fn, name):
    for _ in range(BENCH_WARMUP):
        fn()
    times = []
    for _ in range(BENCH_ITERS):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    res = {"mean_ms": round(statistics.mean(times), 1),
           "median_ms": round(statistics.median(times), 1),
           "min_ms": round(min(times), 1),
           "max_ms": round(max(times), 1)}
    print(f"[bench] {name}: mean {res['mean_ms']} ms, "
          f"median {res['median_ms']} ms "
          f"(min {res['min_ms']}, max {res['max_ms']}, "
          f"n={BENCH_ITERS})", flush=True)
    return res


def export_onnx(model, sample_tensor):
    torch.onnx.export(
        model, sample_tensor.unsqueeze(0), ONNX_PATH, dynamo=False,
        input_names=["input"],
        output_names=["cls0", "cls1", "cls2", "reg0", "reg1", "reg2",
                      "ctr0", "ctr1", "ctr2"],
        opset_version=17)
    size_mb = os.path.getsize(ONNX_PATH) / 1e6
    print(f"[onnx] exported {ONNX_PATH} ({size_mb:.1f} MB)", flush=True)
    # Verify ONNX matches PyTorch on the same input (self-check).
    import onnxruntime as ort
    sess = ort.InferenceSession(ONNX_PATH,
                                providers=["CPUExecutionProvider"])
    with torch.no_grad():
        pt_outs = [o.numpy() for grp in model(sample_tensor.unsqueeze(0))
                   for o in grp]
    ort_outs = sess.run(None, {"input": sample_tensor.unsqueeze(0).numpy()})
    assert len(ort_outs) == len(pt_outs) == 9
    max_err = max(float(np.abs(a - b).max())
                  for a, b in zip(ort_outs, pt_outs))
    # 1e-3 is the standard fp32 ONNX-vs-PyTorch tolerance (different
    # kernels/order); measured 3.4e-4 on this model — negligible on logits.
    assert max_err < 1e-3, f"ONNX mismatch: max err {max_err}"
    print(f"[onnx] verified vs PyTorch (max abs err {max_err:.2e})",
          flush=True)
    return sess, size_mb


def main():
    os.makedirs(ANNOT_DIR, exist_ok=True)
    cfg = dict(CFG)
    cfg["score_thresh"] = 0.05  # decode low; run_clip filters to 0.3
    model = load_model()
    results = {"checkpoint": CKPT, "score_thresh": SCORE_THRESH,
               "table_margin": TABLE_MARGIN, "clips": []}
    for clip in CLIPS:
        results["clips"].append(run_clip(model, cfg, clip))

    # Latency on one real frame (first sampled frame of clip 1).
    cap = cv2.VideoCapture(os.path.join(FOOTAGE, CLIPS[0]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    _, frame0 = cap.read()
    cap.release()
    tensor0 = preprocess(frame0)
    results["latency"] = {
        "pytorch_forward_ms": bench(
            lambda: _forward_nograd(model, tensor0),
            "PyTorch forward (CPU)"),
        "pytorch_end_to_end_ms": bench(
            lambda: detect(model, preprocess(frame0), cfg),
            "PyTorch end-to-end incl. preprocess+decode (CPU)"),
    }
    # Save now so clip results survive an ONNX failure (as happened once).
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    sess, size_mb = export_onnx(model, tensor0)
    np_input = tensor0.unsqueeze(0).numpy()
    results["latency"]["onnx_forward_ms"] = bench(
        lambda: sess.run(None, {"input": np_input}), "ONNX forward (CPU)")
    results["onnx"] = {"path": ONNX_PATH, "size_mb": round(size_mb, 1)}

    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("[done] results.json + annotated frames + ONNX written", flush=True)


if __name__ == "__main__":
    main()
