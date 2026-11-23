#!/usr/bin/env python3
"""
Restaurant Table Detector — RUN 6 training script.

Run-6 changes vs the proven run-5 train.py (DO NOT backport to train.py):
  * P2 LEVEL: a stride-4 FPN level from the backbone's S2 output, so
    distant tables (~16x13 px at 512 input) get a level of their own.
    Backbone returns [C2, C3, C4, C5]; FPN has 4 laterals; the head has
    4 per-level scales; STRIDES = (4, 8, 16, 32); REG_RANGES =
    ((0, 32), (32, 64), (64, 128), (128, 10000)).
  * COPY-PASTE AUGMENTATION: small table crops are pasted at reduced
    scale elsewhere in the same image (max 3/image, IoU-guarded), so
    the model sees more distant-scale tables. Toggle: --no-copy-paste
    (default ON; OFF reproduces run-5 augmentation exactly).
  * INFERENCE FILTER (not in this file — see
    footage-test/run6-retest/run6_retest.py): drop TABLE boxes covering
    >25% of the frame.

From-scratch small vision model (~5.4M params, random init, NO pretrained
weights) that detects dining tables, people and chairs in restaurant frames.
Trained on a filtered COCO 2017 subset. Designed for Kaggle T4.

Run on Kaggle:
    python train6.py --data-dir /kaggle/input/... \
        --ckpt-dir /kaggle/working/checkpoints \
        --epochs 14 --img-size 512 --batch-size 16 --lr 5e-4 \
        --train-subset 48000 --val-subset 500 --skip-download

Checkpoints are saved every 2 epochs + best + final. Re-running resumes
automatically from the latest checkpoint in --ckpt-dir (use --no-resume
to start fresh).
"""

import argparse
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import batched_nms

# AMP: torch.cuda.amp works across torch 2.x versions on Colab.
try:
    from torch.cuda.amp import GradScaler, autocast
except ImportError:  # very old torch fallback
    from torch.amp import GradScaler, autocast  # type: ignore

# --- CELL: config ---

# COCO 2017 category ids (verified against the COCO category list):
#   person = 1, chair = 62, dining table = 67  (61 is "cake" — do NOT use)
COCO_CAT_TO_CLASS = {1: 0, 62: 1, 67: 2}
CLASSES = ["person", "chair", "dining table"]
# Optional extra classes (one-line change: add to COCO_CAT_TO_CLASS +
# CLASSES): cup = 47, bottle = 44, bowl = 51.

COCO_URLS = {
    "train_images": "https://images.cocodataset.org/zips/train2017.zip",
    "val_images": "https://images.cocodataset.org/zips/val2017.zip",
    "annotations": "https://images.cocodataset.org/annotations/annotations_trainval2017.zip",
}

# Single source of truth for hyperparameters. The notebook overrides the
# three paths for Colab (Drive) after importing this cell.
CFG = dict(
    data_dir="./coco",          # COCO lives here (local Colab disk: /content/coco)
    ckpt_dir="./checkpoints",   # Drive on Colab so weights survive disconnects
    demo_dir="./demo",          # Drive on Colab
    img_size=320,
    num_classes=len(CLASSES),
    train_subset=32000,         # images sampled from COCO train (with our classes)
    val_subset=500,             # images sampled from COCO val
    batch_size=32,
    epochs=25,
    lr=1e-3,                  # run 1 diverged (NaN from epoch 3) at 2e-3
    weight_decay=1e-4,
    warmup_steps=2000,          # run 4: 1 epoch of images at batch 16 (2000x16 = 32000, same as run 3's 1000x32)
    num_workers=4,
    seed=42,
    resume=True,                # auto-resume from latest checkpoint if present
    save_every=2,               # checkpoint every N epochs (+ best + final); run 4 died ep1 with 5, nothing saved
    fpn_width=128,
    copy_paste=True,         # run 6: paste small table crops at reduced
                             # scale (distant-table augmentation); OFF =
                             # run-5 augmentation exactly
    score_thresh=0.05,          # inference score threshold (before NMS)
    nms_thresh=0.5,
    max_detections=100,
    allow_cpu=False,            # fail fast without a GPU (CPU training = ~20h)
    device="cuda",              # cuda | xla (Kaggle TPU) | cpu
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_params(model):
    return sum(p.numel() for p in model.parameters())

# --- CELL: data ---

def _reporthook(block_num, block_size, total_size):
    """Progress printer for urlretrieve (prints every ~512 MB)."""
    downloaded = block_num * block_size
    if total_size > 0 and (downloaded % (512 * 1024 * 1024) < block_size
                           or downloaded >= total_size):
        pct = 100.0 * downloaded / total_size
        print(f"  ... {downloaded / 1e9:.2f} / {total_size / 1e9:.2f} GB "
              f"({pct:.0f}%)", flush=True)


def download_file(url, dest, retries=1):
    """Download with one retry. Tries curl, then wget, then urllib.

    Colab runtimes sometimes fail Python's SSL verification against
    images.cocodataset.org (hostname mismatch); curl/wget use the system
    TLS stack and usually succeed where urllib fails.
    Returns True on success, False otherwise.
    """
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and os.path.getsize(dest) > 1024 * 1024:
        print(f"[data] already present: {dest} "
              f"({os.path.getsize(dest) / 1e9:.2f} GB), skipping download")
        return True
    for attempt in range(retries + 1):
        # 1) curl (system CA store, resume-capable)
        try:
            print(f"[data] downloading {url} via curl "
                  f"(attempt {attempt + 1}) ...", flush=True)
            r = subprocess.run(
                ["curl", "-L", "--fail", "--retry", "3", "--retry-delay",
                 "5", "-C", "-", "-o", dest, url],
                capture_output=True, text=True, timeout=7200)
            if r.returncode == 0 and os.path.getsize(dest) > 1024 * 1024:
                print(f"[data] done: {dest} "
                      f"({os.path.getsize(dest) / 1e9:.2f} GB)", flush=True)
                return True
            print(f"[data] curl failed: {r.stderr.strip()[-300:]}",
                  flush=True)
        except Exception as e:  # noqa: BLE001 - fall through to wget
            print(f"[data] curl error: {e}", flush=True)
        # 2) wget fallback
        try:
            print(f"[data] trying wget (attempt {attempt + 1}) ...",
                  flush=True)
            r = subprocess.run(
                ["wget", "-c", "-O", dest, url],
                capture_output=True, text=True, timeout=7200)
            if r.returncode == 0 and os.path.getsize(dest) > 1024 * 1024:
                print(f"[data] done: {dest} "
                      f"({os.path.getsize(dest) / 1e9:.2f} GB)", flush=True)
                return True
            print(f"[data] wget failed: {r.stderr.strip()[-300:]}",
                  flush=True)
        except Exception as e:  # noqa: BLE001 - fall through to urllib
            print(f"[data] wget error: {e}", flush=True)
        # 3) urllib fallback (original path)
        try:
            print(f"[data] trying urllib (attempt {attempt + 1}) ...",
                  flush=True)
            urllib.request.urlretrieve(url, dest, reporthook=_reporthook)
            print(f"[data] done: {dest} "
                  f"({os.path.getsize(dest) / 1e9:.2f} GB)", flush=True)
            return True
        except Exception as e:  # noqa: BLE001 - fall through to insecure
            print(f"[data] download failed (attempt {attempt + 1}): {e}",
                  flush=True)
        # 4) LAST RESORT: insecure download. The cert for
        # images.cocodataset.org verifies fine outside Colab (checked
        # 2026-11-15); the Colab runtime's egress proxy presents a
        # mismatched cert for this host, so every verified client fails.
        # These are public dataset zips; integrity is verified by the
        # zip CRC check during extraction, and sizes are logged.
        for tool, cmd in (
            ("curl -k", ["curl", "-k", "-L", "--fail", "--retry", "3",
                         "--retry-delay", "5", "-C", "-", "-o", dest, url]),
            ("wget --no-check-certificate",
             ["wget", "--no-check-certificate", "-c", "-O", dest, url]),
        ):
            try:
                print(f"[data] trying {tool} (attempt {attempt + 1}) ...",
                      flush=True)
                r = subprocess.run(cmd, capture_output=True, text=True,
                                   timeout=7200)
                if r.returncode == 0 and os.path.getsize(dest) > 1024 * 1024:
                    print(f"[data] done (insecure): {dest} "
                          f"({os.path.getsize(dest) / 1e9:.2f} GB)",
                          flush=True)
                    return True
                print(f"[data] {tool} failed: "
                      f"{r.stderr.strip()[-300:]}", flush=True)
            except Exception as e:  # noqa: BLE001 - try next tool
                print(f"[data] {tool} error: {e}", flush=True)
        if os.path.exists(dest):
            os.remove(dest)  # drop partial file so retry is clean
        if attempt < retries:
            time.sleep(5)
    return False


def dir_has_files(path, min_files):
    """True if `path` is a directory holding at least `min_files` files."""
    return os.path.isdir(path) and len(os.listdir(path)) >= min_files


def unzip_if_needed(zip_path, extract_to, is_done, label):
    """Unzip unless `is_done()` (a callable proving extraction) is True."""
    if is_done():
        print(f"[data] already extracted: {label}")
        return True
    print(f"[data] unzipping {zip_path} ... (a few minutes)", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_to)
    print("[data] unzip done", flush=True)
    return is_done()


def prepare_coco(cfg):
    """Download + extract COCO 2017 (train/val images + annotations).

    Skips anything already on disk. Deletes the big train zip after a
    successful extraction to save Colab disk space.
    """
    data_dir = cfg["data_dir"]
    os.makedirs(data_dir, exist_ok=True)

    free_gb = shutil.disk_usage(data_dir).free / 1e9
    print(f"[data] data dir: {data_dir} (free disk: {free_gb:.1f} GB)")
    if free_gb < 40:
        print("[data] WARNING: less than 40 GB free — COCO train needs ~36 GB "
              "(zip + extracted). Free some space if the download fails.")

    zips = os.path.join(data_dir, "zips")
    ann_zip = os.path.join(zips, "annotations_trainval2017.zip")
    train_zip = os.path.join(zips, "train2017.zip")
    val_zip = os.path.join(zips, "val2017.zip")

    ok = download_file(COCO_URLS["annotations"], ann_zip)
    ok = download_file(COCO_URLS["train_images"], train_zip) and ok
    ok = download_file(COCO_URLS["val_images"], val_zip) and ok
    if not ok:
        raise RuntimeError(
            "[data] COCO download failed after retry. Check network / disk "
            "space and re-run this cell — completed downloads are kept.")

    ann_json = os.path.join(data_dir, "annotations",
                            "instances_train2017.json")
    train_dir = os.path.join(data_dir, "train2017")  # 118,287 images
    val_dir = os.path.join(data_dir, "val2017")      # 5,000 images
    unzip_if_needed(ann_zip, data_dir,
                    lambda: os.path.exists(ann_json), "annotations")
    unzip_if_needed(train_zip, data_dir,
                    lambda: dir_has_files(train_dir, 100000), "train2017")
    unzip_if_needed(val_zip, data_dir,
                    lambda: dir_has_files(val_dir, 4000), "val2017")

    # Save ~18 GB: the zip is no longer needed once images are extracted.
    for zp in (train_zip, val_zip):
        if os.path.exists(zp):
            os.remove(zp)
            print(f"[data] removed zip to save disk: {zp}")
    print("[data] COCO ready.")
    return True


def build_index(cfg, split):
    """Filter COCO annotations to images containing our classes.

    Returns a list of dicts: {file, width, height, boxes [[x1,y1,x2,y2]],
    labels [class_idx]}. Cached as JSON so re-runs are instant.
    """
    assert split in ("train", "val")
    data_dir = cfg["data_dir"]
    n_target = cfg["train_subset"] if split == "train" else cfg["val_subset"]
    index_path = os.path.join(data_dir, f"index_{split}.json")
    if os.path.exists(index_path):
        with open(index_path) as f:
            index = json.load(f)
        print(f"[data] loaded cached {split} index: {len(index)} images")
        return index

    ann_path = os.path.join(
        data_dir, "annotations", f"instances_{split}2017.json")
    print(f"[data] parsing {ann_path} ...", flush=True)
    with open(ann_path) as f:
        coco = json.load(f)

    # Keep only annotations of our classes (skip crowd annotations).
    boxes_by_image = defaultdict(list)
    for ann in coco["annotations"]:
        cls = COCO_CAT_TO_CLASS.get(ann["category_id"])
        if cls is None or ann.get("iscrowd", 0):
            continue
        x, y, w, h = ann["bbox"]
        if w < 2 or h < 2:  # degenerate box
            continue
        boxes_by_image[ann["image_id"]].append(
            ([x, y, x + w, y + h], cls))

    rng = random.Random(cfg["seed"] + (0 if split == "train" else 1000))
    index = []
    for img in coco["images"]:
        items = boxes_by_image.get(img["id"])
        if not items:
            continue
        boxes, labels = zip(*items)
        index.append({
            "file": os.path.join(data_dir, f"{split}2017", img["file_name"]),
            "width": img["width"],
            "height": img["height"],
            "boxes": [list(map(float, b)) for b in boxes],
            "labels": list(labels),
        })
    if split == "train":
        # Run 5: extras (non-COCO file names) are the domain signal —
        # always include ALL of them first, then fill to n_target with
        # COCO images. Plain random sampling would drop ~70% of the
        # run-5 distant-table data. COCO names are 12-digit zero-padded
        # (000000123456.jpg); every extra name differs.
        extras, coco_imgs = [], []
        for item in index:
            base = os.path.basename(item["file"])
            if re.fullmatch(r"\d{12}\.jpg", base):
                coco_imgs.append(item)
            else:
                extras.append(item)
        rng.shuffle(extras)
        rng.shuffle(coco_imgs)
        n_extras = min(len(extras), n_target)
        index = (extras + coco_imgs)[:n_target]
        print(f"[data] {split}: {len(index)} images kept "
              f"({n_extras} extras + {len(index) - n_extras} COCO, "
              f"from {len(coco['images'])} total)")
    else:
        rng.shuffle(index)
        index = index[:n_target]
        print(f"[data] {split}: {len(index)} images kept "
              f"(from {len(coco['images'])} total)")
    with open(index_path, "w") as f:
        json.dump(index, f)
    return index

# --- CELL: dataset ---

class CocoDetDataset(Dataset):
    """COCO detection dataset: resize to square, scale boxes, light aug.

    Run 6 adds copy-paste augmentation (copy_paste=True, train only):
    small table crops are pasted at reduced scale elsewhere in the same
    image, creating extra distant-scale table examples. With
    copy_paste=False the augmentation path is byte-identical to run 5.
    """

    # Copy-paste limits (all in resized img_size coordinates).
    CP_MAX_SIDE = 64      # only paste crops whose longest side is < 64 px
    CP_MIN_SIDE = 8       # skip degenerate/tiny source boxes
    CP_MAX_PASTES = 3     # at most 3 pastes per image
    CP_SCALE = (0.5, 0.9)  # pasted crop is shrunk to 50–90% of its size
    CP_MAX_IOU = 0.3      # skip a paste overlapping an existing box > 0.3
    CP_TABLE_CLASS = 2    # dining table only

    def __init__(self, index, img_size=320, augment=False,
                 copy_paste=False):
        self.index = index
        self.img_size = img_size
        self.augment = augment
        self.copy_paste = copy_paste

    def __len__(self):
        return len(self.index)

    @staticmethod
    def _iou(box, boxes):
        """IoU of one xyxy box (4,) with many (N, 4) — numpy, no torch."""
        x1 = np.maximum(box[0], boxes[:, 0])
        y1 = np.maximum(box[1], boxes[:, 1])
        x2 = np.minimum(box[2], boxes[:, 2])
        y2 = np.minimum(box[3], boxes[:, 3])
        inter = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
        area_b = (box[2] - box[0]) * (box[3] - box[1])
        area_o = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        return inter / np.maximum(area_b + area_o - inter, 1e-9)

    def _copy_paste_tables(self, img, boxes, labels):
        """Paste up to CP_MAX_PASTES small table crops at reduced scale.

        Source = this image's own small table boxes (already resized to
        img_size coords). Each paste is shrunk, placed at a random spot
        fully inside the image, and skipped if it overlaps any existing
        (or already pasted) box with IoU > CP_MAX_IOU. Returns the new
        (img, boxes, labels); the pasted boxes are appended at the end.
        """
        table_idx = [i for i, l in enumerate(labels.tolist())
                     if l == self.CP_TABLE_CLASS]
        small = []
        for i in table_idx:
            w = float(boxes[i, 2] - boxes[i, 0])
            h = float(boxes[i, 3] - boxes[i, 1])
            if self.CP_MIN_SIDE <= min(w, h) and max(w, h) < self.CP_MAX_SIDE:
                small.append(i)
        if not small:
            return img, boxes, labels
        random.shuffle(small)
        new_boxes, new_labels = [], []
        all_boxes = boxes.numpy().copy()  # grows as we paste
        for i in small[:self.CP_MAX_PASTES]:
            x1, y1, x2, y2 = (int(round(v)) for v in boxes[i].tolist())
            w, h = x2 - x1, y2 - y1
            if w < 2 or h < 2:
                continue
            crop = img.crop((x1, y1, x2, y2))
            scale = random.uniform(*self.CP_SCALE)
            nw, nh = max(2, int(round(w * scale))), \
                max(2, int(round(h * scale)))
            if nw >= self.img_size or nh >= self.img_size:
                continue
            crop = crop.resize((nw, nh), Image.BILINEAR)
            placed = False
            for _ in range(10):  # up to 10 tries to find a clean spot
                px = random.randint(0, self.img_size - nw)
                py = random.randint(0, self.img_size - nh)
                cand = np.array([px, py, px + nw, py + nh],
                                dtype=np.float32)
                if len(all_boxes) == 0 or \
                        self._iou(cand, all_boxes).max() <= self.CP_MAX_IOU:
                    img.paste(crop, (px, py))
                    new_boxes.append(cand)
                    new_labels.append(self.CP_TABLE_CLASS)
                    all_boxes = np.vstack([all_boxes, cand[None, :]])
                    placed = True
                    break
            if not placed:
                continue  # no clean spot after 10 tries — skip this crop
        if new_boxes:
            boxes = torch.cat(
                [boxes, torch.tensor(np.stack(new_boxes),
                                     dtype=torch.float32)])
            labels = torch.cat(
                [labels, torch.tensor(new_labels, dtype=torch.int64)])
        return img, boxes, labels

    def __getitem__(self, i):
        item = self.index[i]
        img = Image.open(item["file"]).convert("RGB")
        w0, h0 = item["width"], item["height"]
        boxes = torch.tensor(item["boxes"], dtype=torch.float32)
        labels = torch.tensor(item["labels"], dtype=torch.int64)

        # Resize to square, scale boxes accordingly.
        sx, sy = self.img_size / w0, self.img_size / h0
        img = img.resize((self.img_size, self.img_size),
                         Image.BILINEAR)
        boxes[:, [0, 2]] *= sx
        boxes[:, [1, 3]] *= sy

        if self.augment:
            # Random horizontal flip.
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                x1 = boxes[:, 0].clone()
                x2 = boxes[:, 2].clone()
                boxes[:, 0] = self.img_size - x2
                boxes[:, 2] = self.img_size - x1
            # Mild color jitter (brightness / contrast only — fast).
            if random.random() < 0.5:
                from PIL import ImageEnhance
                img = ImageEnhance.Brightness(img).enhance(
                    random.uniform(0.8, 1.2))
                img = ImageEnhance.Contrast(img).enhance(
                    random.uniform(0.8, 1.2))
            # Run 6 copy-paste: extra distant-scale tables. Runs AFTER
            # flip/jitter so pasted crops land on the final image; the
            # clamp/drop step below still applies to pasted boxes.
            if self.copy_paste:
                img, boxes, labels = self._copy_paste_tables(
                    img, boxes, labels)

        # Clamp boxes inside the image; drop empties.
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, self.img_size)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, self.img_size)
        keep = (boxes[:, 2] - boxes[:, 0] > 1) & \
               (boxes[:, 3] - boxes[:, 1] > 1)
        boxes, labels = boxes[keep], labels[keep]

        arr = np.asarray(img, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        return tensor, {"boxes": boxes, "labels": labels}


def collate(batch):
    images, targets = zip(*batch)
    return torch.stack(images), list(targets)


def build_loaders(cfg, train_index, val_index):
    train_ds = CocoDetDataset(train_index, cfg["img_size"], augment=True,
                              copy_paste=cfg.get("copy_paste", True))
    val_ds = CocoDetDataset(val_index, cfg["img_size"], augment=False)
    train_loader = DataLoader(
        train_ds, batch_size=cfg["batch_size"], shuffle=True,
        num_workers=cfg["num_workers"], pin_memory=True,
        persistent_workers=cfg["num_workers"] > 0,
        collate_fn=collate, drop_last=True)
    val_loader = DataLoader(
        val_ds, batch_size=16, shuffle=False,
        num_workers=cfg["num_workers"], pin_memory=True,
        persistent_workers=cfg["num_workers"] > 0,
        collate_fn=collate)
    print(f"[data] train batches/epoch: {len(train_loader)}, "
          f"val batches: {len(val_loader)}")
    return train_loader, val_loader

# --- CELL: model ---

class DWConvBlock(nn.Module):
    """Depthwise-separable conv block (our own code, MobileNet-STYLE).

    Depthwise 3x3 (one filter per channel) + pointwise 1x1. Much cheaper
    than a regular conv: ~8-9x fewer params for the same channels.
    """

    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.dw = nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False)
        self.bn1 = nn.BatchNorm2d(cin)
        self.pw = nn.Conv2d(cin, cout, 1, 1, 0, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)

    def forward(self, x):
        x = F.relu(self.bn1(self.dw(x)), inplace=True)
        x = F.relu(self.bn2(self.pw(x)), inplace=True)
        return x


# (out_channels, stride, num_blocks). First block of each stage uses the
# stage stride; the rest use stride 1. Input 512 -> stem 256 -> S1 256 ->
# S2 128 (P2, run 6) -> S3 64 (P3) -> S4 32 (P4) -> S5 16 (P5).
BACKBONE_STAGES = [
    (64, 1, 1),
    (128, 2, 3),
    (256, 2, 4),
    (512, 2, 6),
    (1024, 2, 2),
]


class Backbone(nn.Module):
    """Lightweight backbone, random init. Returns [C2, C3, C4, C5].

    Run 6: S2 (128 ch, stride 4) is returned too — it feeds the P2 FPN
    level for tiny/distant objects. The backbone itself is unchanged
    (same stages, same weights layout as run 5)."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        stages = []
        cin = 32
        for cout, stride, repeats in BACKBONE_STAGES:
            blocks = [DWConvBlock(cin, cout, stride)]
            blocks += [DWConvBlock(cout, cout, 1)
                       for _ in range(repeats - 1)]
            stages.append(nn.Sequential(*blocks))
            cin = cout
        self.stages = nn.ModuleList(stages)

    def forward(self, x):
        x = self.stem(x)
        outs = []
        for i, stage in enumerate(self.stages):
            x = stage(x)
            if i >= 1:  # S2..S5 -> C2 (128x128), C3 (64x64),
                        # C4 (32x32), C5 (16x16) at 512 input
                outs.append(x)
        return outs


class FPN(nn.Module):
    """Feature pyramid: top-down fusion, all levels -> fpn_width channels.

    Run 6: 4 levels (P2..P5). P2 = lateral(C2) + upsample(P3), same
    top-down pattern as the other levels."""

    def __init__(self, in_channels=(128, 256, 512, 1024), width=128):
        super().__init__()
        self.lateral = nn.ModuleList(
            [nn.Conv2d(c, width, 1) for c in in_channels])
        self.out = nn.ModuleList(
            [nn.Conv2d(width, width, 3, 1, 1) for _ in in_channels])

    def forward(self, feats):
        c2, c3, c4, c5 = feats
        p5 = self.lateral[3](c5)
        p4 = self.lateral[2](c4) + F.interpolate(
            p5, scale_factor=2, mode="nearest")
        p3 = self.lateral[1](c3) + F.interpolate(
            p4, scale_factor=2, mode="nearest")
        p2 = self.lateral[0](c2) + F.interpolate(
            p3, scale_factor=2, mode="nearest")
        return [self.out[0](p2), self.out[1](p3),
                self.out[2](p4), self.out[3](p5)]


class DetectionHead(nn.Module):
    """Shared anchor-free (FCOS-style) head for all 4 FPN levels (run 6).

    Per location predicts: class logits (C), centerness (1), and
    l/t/r/b distances to the box edges (4). One learnable scale per
    level rescales the regression output (helps from-scratch training).
    """

    def __init__(self, width=128, num_classes=3, num_levels=4, num_convs=4):
        super().__init__()
        tower = []
        for _ in range(num_convs):
            tower += [nn.Conv2d(width, width, 3, 1, 1),
                      nn.GroupNorm(32, width),
                      nn.ReLU(inplace=True)]
        self.cls_tower = nn.Sequential(*tower)
        tower = []
        for _ in range(num_convs):
            tower += [nn.Conv2d(width, width, 3, 1, 1),
                      nn.GroupNorm(32, width),
                      nn.ReLU(inplace=True)]
        self.reg_tower = nn.Sequential(*tower)
        self.cls_pred = nn.Conv2d(width, num_classes, 3, 1, 1)
        self.reg_pred = nn.Conv2d(width, 4, 3, 1, 1)
        self.ctr_pred = nn.Conv2d(width, 1, 3, 1, 1)
        # Focal-loss prior: start with low foreground probability.
        nn.init.constant_(self.cls_pred.bias, -2.19)
        self.scales = nn.ParameterList(
            [nn.Parameter(torch.ones(1)) for _ in range(num_levels)])

    def forward(self, features):
        cls_out, reg_out, ctr_out = [], [], []
        for i, feat in enumerate(features):
            cls_out.append(self.cls_pred(self.cls_tower(feat)))
            reg_feat = self.reg_tower(feat)  # shared by reg + centerness
            reg = self.reg_pred(reg_feat)
            # ReLU: distances must be >= 0. Per-level learnable scale.
            reg_out.append(F.relu(reg) * self.scales[i].exp())
            ctr_out.append(self.ctr_pred(reg_feat))
        return cls_out, reg_out, ctr_out


class TableDetector(nn.Module):
    """Backbone + FPN + anchor-free head. Input (B, 3, 512, 512).

    Run 6 adds the P2 level (stride 4). REG_RANGES follow run 5's
    convention (upper bound = 8x stride): a distant table ~16 px wide
    has max l/t/r/b distance ~8 px from a near-centre location (at most
    ~16 px from any inside location), so it lands in P2's (0, 32) band;
    P3 takes 32–64 px, P4 64–128 px, P5 everything bigger.
    """

    STRIDES = (4, 8, 16, 32)  # P2, P3, P4, P5
    # Max box size (pixels) each level is responsible for.
    REG_RANGES = ((0, 32), (32, 64), (64, 128), (128, 10000))

    def __init__(self, num_classes=3, fpn_width=128):
        super().__init__()
        self.backbone = Backbone()
        self.fpn = FPN(width=fpn_width)
        self.head = DetectionHead(width=fpn_width,
                                  num_classes=num_classes)

    def forward(self, x):
        feats = self.fpn(self.backbone(x))
        return self.head(feats)  # (cls, reg, ctr) lists, one per level

# --- CELL: fcos ---

def level_locations(h, w, stride, device):
    """Centre coordinates (in input pixels) of every cell of one level."""
    xs = (torch.arange(w, device=device) + 0.5) * stride
    ys = (torch.arange(h, device=device) + 0.5) * stride
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)  # (H*W, 2)


@torch.no_grad()
def compute_targets(locations, gt_boxes, gt_labels, reg_range, num_classes):
    """FCOS target assignment for ONE image and ONE level.

    A location is positive if it falls inside a GT box whose size fits
    this level's range. If several boxes match, the smallest wins.
    Returns (cls_target (N, C) float, reg_target (N, 4), ctr_target (N,),
    positive_mask (N,)).
    """
    n = locations.shape[0]
    device = locations.device
    cls_t = torch.zeros(n, num_classes, device=device)
    reg_t = torch.zeros(n, 4, device=device)
    ctr_t = torch.zeros(n, device=device)
    pos = torch.zeros(n, dtype=torch.bool, device=device)
    if gt_boxes.numel() == 0:
        return cls_t, reg_t, ctr_t, pos

    # l/t/r/b of every location w.r.t. every GT box: (N, G, 4)
    x, y = locations[:, 0:1], locations[:, 1:2]          # (N, 1)
    x1, y1, x2, y2 = (gt_boxes[:, 0], gt_boxes[:, 1],
                     gt_boxes[:, 2], gt_boxes[:, 3])    # (G,)
    l, t = x - x1, y - y1
    r, b = x2 - x, y2 - y
    ltrb = torch.stack([l, t, r, b], dim=2)             # (N, G, 4)
    inside = ltrb.min(dim=2).values > 0                 # (N, G)
    max_dist = ltrb.max(dim=2).values
    in_range = (max_dist >= reg_range[0]) & (max_dist < reg_range[1])
    area = (x2 - x1) * (y2 - y1)                        # (G,)
    area = area.unsqueeze(0).expand_as(inside)
    area = torch.where(inside & in_range, area,
                       torch.full_like(area, float("inf")))
    best_area, best_idx = area.min(dim=1)               # (N,)
    pos = best_area < float("inf")
    if not pos.any():
        return cls_t, reg_t, ctr_t, pos

    chosen = ltrb[pos, best_idx[pos]]                   # (P, 4)
    reg_t[pos] = chosen
    cls_t[pos, gt_labels[best_idx[pos]]] = 1.0
    l_, t_, r_, b_ = (chosen[:, 0], chosen[:, 1],
                      chosen[:, 2], chosen[:, 3])
    # Centerness: min/max on each axis (1 at the box centre, ->0 at edges).
    ctr_t[pos] = torch.sqrt(
        (torch.minimum(l_, r_) / torch.maximum(l_, r_).clamp(min=1e-6)) *
        (torch.minimum(t_, b_) / torch.maximum(t_, b_).clamp(min=1e-6)))
    return cls_t, reg_t, ctr_t, pos


def sigmoid_focal_loss(logits, targets, alpha=0.25, gamma=2.0):
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, targets,
                                            reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    return (alpha_t * (1 - p_t) ** gamma * ce).sum()


def iou_loss(pred_boxes, gt_boxes):
    """1 - IoU, averaged. Boxes are (N, 4) xyxy."""
    x1 = torch.maximum(pred_boxes[:, 0], gt_boxes[:, 0])
    y1 = torch.maximum(pred_boxes[:, 1], gt_boxes[:, 1])
    x2 = torch.minimum(pred_boxes[:, 2], gt_boxes[:, 2])
    y2 = torch.minimum(pred_boxes[:, 3], gt_boxes[:, 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    area_p = (pred_boxes[:, 2] - pred_boxes[:, 0]).clamp(min=0) * \
             (pred_boxes[:, 3] - pred_boxes[:, 1]).clamp(min=0)
    area_g = (gt_boxes[:, 2] - gt_boxes[:, 0]).clamp(min=0) * \
             (gt_boxes[:, 3] - gt_boxes[:, 1]).clamp(min=0)
    union = area_p + area_g - inter
    return (1 - inter / union.clamp(min=1e-6)).mean()


def fcos_loss(cls_out, reg_out, ctr_out, targets, model, img_size):
    """Full FCOS loss over a batch. Returns (total, cls, reg, ctr)."""
    device = cls_out[0].device
    num_classes = cls_out[0].shape[1]
    all_cls_logits, all_cls_t = [], []
    all_reg_pred, all_reg_t = [], []
    all_ctr_pred, all_ctr_t, all_pos_locs = [], [], []
    n_pos = 0
    for lvl, (cls_l, reg_l, ctr_l) in enumerate(
            zip(cls_out, reg_out, ctr_out)):
        b, _, h, w = cls_l.shape
        locs = level_locations(h, w, model.STRIDES[lvl], device)
        cls_l = cls_l.permute(0, 2, 3, 1).reshape(b, -1, num_classes)
        reg_l = reg_l.permute(0, 2, 3, 1).reshape(b, -1, 4)
        ctr_l = ctr_l.permute(0, 2, 3, 1).reshape(b, -1)
        for i in range(b):
            cls_t, reg_t, ctr_t, pos = compute_targets(
                locs, targets[i]["boxes"].to(device),
                targets[i]["labels"].to(device),
                model.REG_RANGES[lvl], num_classes)
            all_cls_logits.append(cls_l[i])
            all_cls_t.append(cls_t)
            n_pos += int(pos.sum())
            if pos.any():
                all_reg_pred.append(reg_l[i][pos])
                all_reg_t.append(reg_t[pos])
                all_ctr_pred.append(ctr_l[i][pos])
                all_ctr_t.append(ctr_t[pos])
                all_pos_locs.append(locs[pos])
    n_pos = max(n_pos, 1)
    cls_logits = torch.cat(all_cls_logits)
    cls_t = torch.cat(all_cls_t)
    loss_cls = sigmoid_focal_loss(cls_logits, cls_t) / n_pos
    if all_reg_pred:
        # Clamp distances: unbounded reg outputs make absurd boxes.
        reg_pred = torch.cat(all_reg_pred).clamp(0, img_size)
        reg_t = torch.cat(all_reg_t)
        ctr_pred = torch.cat(all_ctr_pred)
        ctr_t = torch.cat(all_ctr_t)
        pos_locs = torch.cat(all_pos_locs)
        # Decode predicted ltrb -> xyxy using the positive locations.
        pred_boxes = torch.stack([
            pos_locs[:, 0] - reg_pred[:, 0],
            pos_locs[:, 1] - reg_pred[:, 1],
            pos_locs[:, 0] + reg_pred[:, 2],
            pos_locs[:, 1] + reg_pred[:, 3]], dim=1)
        gt_boxes = torch.stack([
            pos_locs[:, 0] - reg_t[:, 0],
            pos_locs[:, 1] - reg_t[:, 1],
            pos_locs[:, 0] + reg_t[:, 2],
            pos_locs[:, 1] + reg_t[:, 3]], dim=1)
        loss_reg = iou_loss(pred_boxes, gt_boxes)
        loss_ctr = F.binary_cross_entropy_with_logits(ctr_pred, ctr_t)
    else:
        loss_reg = cls_logits.sum() * 0.0
        loss_ctr = cls_logits.sum() * 0.0
    return loss_cls + loss_reg + loss_ctr, loss_cls, loss_reg, loss_ctr


@torch.no_grad()
def decode_detections(cls_out, reg_out, ctr_out, model, cfg):
    """Inference: per-image dicts of boxes / scores / labels after NMS."""
    device = cls_out[0].device
    if device.type == "xla":
        # batched_nms has no XLA kernel — decode on CPU (eval only).
        cls_out = [c.cpu() for c in cls_out]
        reg_out = [r.cpu() for r in reg_out]
        ctr_out = [c.cpu() for c in ctr_out]
        device = torch.device("cpu")
    batch = cls_out[0].shape[0]
    results = []
    for i in range(batch):
        boxes_all, scores_all, labels_all = [], [], []
        for lvl in range(len(cls_out)):
            cls_l = cls_out[lvl][i]   # (C, H, W)
            reg_l = reg_out[lvl][i]   # (4, H, W)
            ctr_l = ctr_out[lvl][i]   # (1, H, W)
            n_cls, h, w = cls_l.shape
            locs = level_locations(h, w, model.STRIDES[lvl], device)
            scores = torch.sigmoid(cls_l).permute(1, 2, 0).reshape(-1, n_cls) \
                * torch.sigmoid(ctr_l).reshape(-1, 1)
            reg = reg_l.permute(1, 2, 0).reshape(-1, 4)
            boxes = torch.stack([
                locs[:, 0] - reg[:, 0], locs[:, 1] - reg[:, 1],
                locs[:, 0] + reg[:, 2], locs[:, 1] + reg[:, 3]], dim=1)
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, cfg["img_size"])
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, cfg["img_size"])
            keep = scores > cfg["score_thresh"]
            if not keep.any():
                continue
            idx = torch.nonzero(keep)
            boxes_all.append(boxes[idx[:, 0]])
            scores_all.append(scores[idx[:, 0], idx[:, 1]])
            labels_all.append(idx[:, 1])
        if not boxes_all:
            results.append({"boxes": torch.zeros(0, 4, device=device),
                            "scores": torch.zeros(0, device=device),
                            "labels": torch.zeros(0, dtype=torch.int64,
                                                  device=device)})
            continue
        boxes = torch.cat(boxes_all)
        scores = torch.cat(scores_all)
        labels = torch.cat(labels_all)
        keep = batched_nms(boxes, scores, labels, cfg["nms_thresh"])
        keep = keep[:cfg["max_detections"]]
        results.append({"boxes": boxes[keep], "scores": scores[keep],
                        "labels": labels[keep]})
    return results

# --- CELL: train ---

def _xm():
    """torch_xla's xm module, imported lazily (CUDA/CPU runs don't need it)."""
    import torch_xla.core.xla_model as xm
    return xm


def _load_map_location(device):
    """torch.load map_location: XLA can't map-load, load to CPU instead
    (load_state_dict moves params to the model device afterwards)."""
    return "cpu" if device.type == "xla" else device


def get_device(cfg):
    want = cfg.get("device", "cuda")
    if want == "xla":
        device = _xm().xla_device()
        print(f"[train] TPU: {device}")
        return device
    if want == "cpu":
        print("[train] device=cpu (explicit).")
        return torch.device("cpu")
    if torch.cuda.is_available():
        print(f"[train] GPU: {torch.cuda.get_device_name(0)}")
        return torch.device("cuda")
    if not cfg["allow_cpu"]:
        raise RuntimeError(
            "[train] No GPU found! Training from scratch on CPU would take "
            "~20 hours. In Colab: Runtime -> Change runtime type -> T4 GPU, "
            "then re-run. (Override with --allow-cpu if you really mean it.)")
    print("[train] WARNING: no GPU, training on CPU (very slow).")
    return torch.device("cpu")


def latest_checkpoint(ckpt_dir):
    """Newest checkpoint_ep*.pt (or final.pt) in the dir, or None."""
    if not os.path.isdir(ckpt_dir):
        return None
    cands = [f for f in os.listdir(ckpt_dir)
             if f.startswith("checkpoint_ep") and f.endswith(".pt")]
    if not cands:
        final = os.path.join(ckpt_dir, "final.pt")
        return final if os.path.exists(final) else None
    cands.sort(key=lambda f: int(f[len("checkpoint_ep"):-len(".pt")]))
    return os.path.join(ckpt_dir, cands[-1])


def save_checkpoint(path, model, optimizer, scheduler, epoch, best_map, cfg):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler else None,
        "best_map": best_map,
        "cfg": cfg,
    }
    if cfg.get("device") == "xla":
        # xm.save moves XLA tensors to CPU and saves on master only.
        _xm().save(state, path)
    else:
        torch.save(state, path)
    print(f"[train] saved checkpoint: {path}", flush=True)


def train(cfg, train_loader, val_loader):
    """Full training run with resume, checkpointing and periodic eval."""
    set_seed(cfg["seed"])
    device = get_device(cfg)
    torch.backends.cudnn.benchmark = True  # fixed 320x320 input -> faster
    os.makedirs(cfg["ckpt_dir"], exist_ok=True)

    model = TableDetector(cfg["num_classes"], cfg["fpn_width"]).to(device)
    n_params = count_params(model)
    print(f"[model] parameters: {n_params:,} "
          f"({n_params / 1e6:.2f}M) — random init, no pretrained weights",
          flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                                  weight_decay=cfg["weight_decay"])
    total_steps = len(train_loader) * cfg["epochs"]
    warmup = cfg["warmup_steps"]

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(total_steps - warmup, 1)
        return 0.5 * (1 + math.cos(math.pi * prog))  # cosine -> ~0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = GradScaler() if device.type == "cuda" else None

    start_epoch, best_map, global_step = 0, 0.0, 0
    nan_steps = 0  # non-finite loss steps skipped (fail fast at 10)
    history = []
    if cfg["resume"]:
        ckpt = latest_checkpoint(cfg["ckpt_dir"])
        if ckpt:
            print(f"[train] resuming from {ckpt} ...", flush=True)
            state = torch.load(ckpt,
                               map_location=_load_map_location(device))
            model.load_state_dict(state["model_state"])
            optimizer.load_state_dict(state["optimizer_state"])
            if state.get("scheduler_state"):
                scheduler.load_state_dict(state["scheduler_state"])
            start_epoch = state["epoch"] + 1
            best_map = state.get("best_map", 0.0)
            global_step = start_epoch * len(train_loader)
            print(f"[train] resumed at epoch {start_epoch} "
                  f"(best mAP so far: {best_map:.3f})", flush=True)
    if start_epoch >= cfg["epochs"]:
        print("[train] already finished all epochs — nothing to do.")
        return model, history

    print(f"[train] epochs {start_epoch}..{cfg['epochs'] - 1}, "
          f"{len(train_loader)} steps/epoch, batch {cfg['batch_size']}",
          flush=True)
    for epoch in range(start_epoch, cfg["epochs"]):
        model.train()
        t0 = time.time()
        run_loss = run_cls = run_reg = run_ctr = 0.0
        counted = 0  # finite-loss steps this epoch
        for step, (images, targets) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            with autocast(enabled=device.type == "cuda"):
                cls_out, reg_out, ctr_out = model(images)
            # Loss in fp32: box areas overflow fp16 (max 65504) once
            # predicted boxes grow — run 1 went NaN from epoch 3.
            with autocast(enabled=False):
                loss, l_cls, l_reg, l_ctr = fcos_loss(
                    [c.float() for c in cls_out],
                    [r.float() for r in reg_out],
                    [c.float() for c in ctr_out],
                    targets, model, cfg["img_size"])
            if not torch.isfinite(loss):
                nan_steps += 1
                print(f"[train] WARNING: non-finite loss at epoch {epoch} "
                      f"step {step + 1} (count {nan_steps}) — skipping "
                      f"update", flush=True)
                if nan_steps >= 10:
                    raise RuntimeError(
                        "[train] loss non-finite 10 times — aborting, "
                        "the recipe needs fixing")
                continue
            counted += 1
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if device.type == "xla":
                    _xm().optimizer_step(optimizer)  # flushes the XLA graph
                else:
                    optimizer.step()
            scheduler.step()
            global_step += 1
            run_loss += float(loss)
            run_cls += float(l_cls)
            run_reg += float(l_reg)
            run_ctr += float(l_ctr)
            if (step + 1) % 100 == 0:
                n = counted
                print(f"  epoch {epoch} step {n}/{len(train_loader)} "
                      f"loss {run_loss / n:.3f} "
                      f"(cls {run_cls / n:.3f} reg {run_reg / n:.3f} "
                      f"ctr {run_ctr / n:.3f}) "
                      f"lr {scheduler.get_last_lr()[0]:.2e} "
                      f"{time.time() - t0:.0f}s", flush=True)
        if counted == 0:
            raise RuntimeError("[train] no finite step in this epoch — "
                               "aborting, the recipe needs fixing")
        rec = {"epoch": epoch,
               "loss": run_loss / counted,
               "cls": run_cls / counted,
               "reg": run_reg / counted,
               "ctr": run_ctr / counted,
               "minutes": (time.time() - t0) / 60}
        # Eval every 5 epochs and at the end (drives best.pt).
        if (epoch + 1) % 5 == 0 or epoch == cfg["epochs"] - 1:
            mean_ap, per_class = evaluate_map(model, val_loader, device, cfg)
            rec["val_map50"] = mean_ap
            rec["per_class_map50"] = per_class
            if mean_ap > best_map:
                best_map = mean_ap
                save_checkpoint(os.path.join(cfg["ckpt_dir"], "best.pt"),
                                model, optimizer, scheduler, epoch,
                                best_map, cfg)
        history.append(rec)
        print(f"[train] epoch {epoch} done in {rec['minutes']:.1f} min — "
              f"loss {rec['loss']:.3f}"
              + (f" val mAP@0.5 {rec['val_map50']:.3f}"
                 if "val_map50" in rec else ""), flush=True)
        if (epoch + 1) % cfg["save_every"] == 0:
            save_checkpoint(
                os.path.join(cfg["ckpt_dir"], f"checkpoint_ep{epoch}.pt"),
                model, optimizer, scheduler, epoch, best_map, cfg)
        with open(os.path.join(cfg["ckpt_dir"], "history.json"), "w") as f:
            json.dump(history, f, indent=2)

    save_checkpoint(os.path.join(cfg["ckpt_dir"], "final.pt"),
                    model, optimizer, scheduler, cfg["epochs"] - 1,
                    best_map, cfg)
    print(f"[train] DONE. best val mAP@0.5: {best_map:.3f}", flush=True)
    return model, history


def _ap_from_matches(matches, npos):
    """VOC-style all-point interpolated AP from sorted (score, is_tp)."""
    if npos == 0:
        return 0.0
    if not matches:
        return 0.0
    matches.sort(key=lambda t: -t[0])
    tp = np.cumsum([1 if m else 0 for _, m in matches]).astype(float)
    fp = np.cumsum([0 if m else 1 for _, m in matches]).astype(float)
    precision = tp / np.maximum(tp + fp, 1e-9)
    recall = tp / npos
    # Precision envelope (monotonically decreasing from the right).
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])
    # Integrate over recall steps.
    ap = 0.0
    prev_r = 0.0
    for p, r in zip(precision, recall):
        ap += (r - prev_r) * p
        prev_r = r
    return float(ap)


def _box_iou(box, boxes):
    """IoU of one box (4,) with many boxes (N, 4)."""
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
    area_b = (box[2] - box[0]) * (box[3] - box[1])
    area_o = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area_b + area_o - inter, 1e-9)


def evaluate_map(model, val_loader, device, cfg):
    """mAP@0.5 over the val loader (own implementation, no pycocotools)."""
    model.eval()
    dets = {c: [] for c in range(cfg["num_classes"])}   # (score, img, box)
    gts = defaultdict(lambda: defaultdict(list))        # cls -> img -> boxes
    npos = {c: 0 for c in range(cfg["num_classes"])}
    img_idx = 0
    t0 = time.time()
    for images, targets in val_loader:
        images = images.to(device, non_blocking=True)
        with autocast(enabled=device.type == "cuda"):
            cls_out, reg_out, ctr_out = model(images)
        batch_dets = decode_detections(cls_out, reg_out, ctr_out,
                                       model, cfg)
        for det, tgt in zip(batch_dets, targets):
            for box, score, label in zip(det["boxes"].cpu().numpy(),
                                         det["scores"].cpu().numpy(),
                                         det["labels"].cpu().numpy()):
                dets[int(label)].append((float(score), img_idx, box))
            for box, label in zip(tgt["boxes"].numpy(),
                                  tgt["labels"].numpy()):
                gts[int(label)][img_idx].append(box)
                npos[int(label)] += 1
            img_idx += 1
    per_class = {}
    for c in range(cfg["num_classes"]):
        matched = {img: np.zeros(len(b), dtype=bool)
                   for img, b in gts[c].items()}
        matches = []
        for score, img, box in dets[c]:
            gt_boxes = gts[c].get(img)
            is_tp = False
            if gt_boxes:
                arr = np.array(gt_boxes)
                ious = _box_iou(box, arr)
                j = int(np.argmax(ious))
                if ious[j] >= 0.5 and not matched[img][j]:
                    matched[img][j] = True
                    is_tp = True
            matches.append((score, is_tp))
        per_class[CLASSES[c]] = round(_ap_from_matches(matches, npos[c]), 4)
    mean_ap = float(np.mean(list(per_class.values()))) if per_class else 0.0
    print(f"[eval] mAP@0.5: {mean_ap:.3f}  per-class: {per_class}  "
          f"({img_idx} images, {time.time() - t0:.0f}s)", flush=True)
    model.train()
    return mean_ap, per_class


BOX_COLORS = {"person": (255, 60, 60),      # red
              "chair": (60, 200, 90),       # green
              "dining table": (70, 130, 255)}  # blue


def save_demo_frames(model, val_index, device, cfg, n=6):
    """Run inference on n val images (prefer ones with dining tables) and
    save annotated frames to the demo dir."""
    os.makedirs(cfg["demo_dir"], exist_ok=True)
    with_tables = [it for it in val_index if 2 in it["labels"]]
    picks = (with_tables + val_index)[:n]
    ds = CocoDetDataset(picks, cfg["img_size"], augment=False)
    model.eval()
    saved = []
    for k in range(len(picks)):
        img_t, _ = ds[k]
        with torch.no_grad():
            with autocast(enabled=device.type == "cuda"):
                cls_out, reg_out, ctr_out = model(
                    img_t.unsqueeze(0).to(device))
            det = decode_detections(cls_out, reg_out, ctr_out,
                                    model, cfg)[0]
        img = Image.open(picks[k]["file"]).convert("RGB")
        w0, h0 = img.size
        draw = ImageDraw.Draw(img)
        for box, score, label in zip(det["boxes"].cpu().numpy(),
                                     det["scores"].cpu().numpy(),
                                     det["labels"].cpu().numpy()):
            name = CLASSES[int(label)]
            # Boxes are in 320x320 coords — scale back to original size.
            x1 = box[0] / cfg["img_size"] * w0
            y1 = box[1] / cfg["img_size"] * h0
            x2 = box[2] / cfg["img_size"] * w0
            y2 = box[3] / cfg["img_size"] * h0
            color = BOX_COLORS[name]
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            draw.text((x1 + 2, max(y1 - 12, 0)),
                      f"{name} {score:.2f}", fill=color)
        out = os.path.join(cfg["demo_dir"], f"demo_{k + 1}.jpg")
        img.save(out, quality=90)
        saved.append(out)
        print(f"[demo] {out} — {len(det['boxes'])} detections", flush=True)
    model.train()
    return saved

# --- CELL: main ---

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default=CFG["data_dir"])
    p.add_argument("--ckpt-dir", default=CFG["ckpt_dir"])
    p.add_argument("--demo-dir", default=CFG["demo_dir"])
    p.add_argument("--epochs", type=int, default=CFG["epochs"])
    p.add_argument("--train-subset", type=int, default=CFG["train_subset"])
    p.add_argument("--val-subset", type=int, default=CFG["val_subset"])
    p.add_argument("--batch-size", type=int, default=CFG["batch_size"])
    p.add_argument("--img-size", type=int, default=CFG["img_size"])
    p.add_argument("--lr", type=float, default=CFG["lr"])
    p.add_argument("--no-copy-paste", action="store_true",
                   help="disable run-6 copy-paste augmentation "
                   "(reproduces run-5 augmentation exactly)")
    p.add_argument("--no-resume", action="store_true",
                   help="ignore existing checkpoints, start from scratch")
    p.add_argument("--allow-cpu", action="store_true",
                   help="train on CPU (very slow — not recommended)")
    p.add_argument("--device", choices=["cuda", "xla", "cpu"],
                   default=CFG["device"],
                   help="device to train on (xla = Kaggle TPU)")
    p.add_argument("--skip-download", action="store_true",
                   help="assume COCO is already in --data-dir")
    p.add_argument("--eval-only", action="store_true",
                   help="load best.pt and run eval + demo only (no training)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cfg = dict(CFG)
    cfg.update(data_dir=args.data_dir, ckpt_dir=args.ckpt_dir,
               demo_dir=args.demo_dir, epochs=args.epochs,
               train_subset=args.train_subset, val_subset=args.val_subset,
               batch_size=args.batch_size, img_size=args.img_size,
               lr=args.lr, copy_paste=not args.no_copy_paste,
               resume=not args.no_resume, allow_cpu=args.allow_cpu,
               device=args.device)
    print(f"[run] config: {json.dumps(cfg, indent=2)}", flush=True)

    if not args.skip_download:
        prepare_coco(cfg)
    train_index = build_index(cfg, "train")
    val_index = build_index(cfg, "val")
    train_loader, val_loader = build_loaders(cfg, train_index, val_index)

    if args.eval_only:
        device = get_device(cfg)
        model = TableDetector(cfg["num_classes"],
                              cfg["fpn_width"]).to(device)
        best = os.path.join(cfg["ckpt_dir"], "best.pt")
        if not os.path.exists(best):
            best = latest_checkpoint(cfg["ckpt_dir"])
        if not best:
            raise RuntimeError("[run] --eval-only but no checkpoint found in "
                               f"{cfg['ckpt_dir']}")
        print(f"[run] loading {best} for eval-only", flush=True)
        model.load_state_dict(
            torch.load(best, map_location=_load_map_location(device))
            ["model_state"])
        evaluate_map(model, val_loader, device, cfg)
        save_demo_frames(model, val_index, device, cfg)
        return

    model, _ = train(cfg, train_loader, val_loader)
    device = next(model.parameters()).device
    evaluate_map(model, val_loader, device, cfg)
    save_demo_frames(model, val_index, device, cfg)
    print("[run] ALL DONE — checkpoints in "
          f"{cfg['ckpt_dir']}, demo frames in {cfg['demo_dir']}")


if __name__ == "__main__":
    main()
