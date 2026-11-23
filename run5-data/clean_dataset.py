#!/usr/bin/env python3
"""Clean one accepted run-5 dataset (COCO or YOLO layout).

Removes, and reports counts for:
  1. corrupt / unreadable images (PIL verify+load fails)
  2. exact + near-duplicate images (64-bit dhash, Hamming <= 4, LSH buckets)
  3. images with zero annotations (COCO) / empty label files (YOLO)
  4. images whose file is missing from disk but listed in annotations

Prunes COCO JSONs / YOLO label files to match. Keeps the FIRST copy of a
duplicate group (sorted by path, deterministic).

Usage: python3 clean_dataset.py <dataset_dir> [--dry-run]
Writes a JSON report next to the dataset dir: <name>.clean-report.json
"""
import sys, os, json, glob, hashlib
from collections import defaultdict

from PIL import Image
import numpy as np

HAMMING_MAX = 2  # greedy only; union-find chaining merged whole CCTV cameras


def dhash(path):
    """64-bit difference hash, grayscale 9x8 -> 8x8 bits. Uses JPEG draft
    downsampling for speed on large photos."""
    try:
        with Image.open(path) as im:
            if im.format == "JPEG":
                im.draft("L", (64, 64))
            im = im.convert("L").resize((9, 8), Image.BILINEAR)
            px = np.asarray(im, dtype=np.int16)
    except Exception:
        return None
    diff = px[:, 1:] > px[:, :-1]
    h = 0
    for b in diff.flatten():
        h = (h << 1) | int(b)
    return h


def hamming(a, b):
    return bin(a ^ b).count("1")


def find_dupes(paths_hashes):
    """paths_hashes: list of (path, hash), sorted. Greedy sequential dedup
    (numpy-vectorized popcount): keep an image unless it is within
    HAMMING_MAX bits of a kept image. Returns set of paths to remove."""
    if not paths_hashes:
        return set()
    hashes = np.array([h for _, h in paths_hashes], dtype=np.uint64)
    kept_idx = []
    remove = set()
    # popcount lookup table for bytes
    _PC = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    for i, (p, h) in enumerate(paths_hashes):
        if kept_idx:
            kept = hashes[np.array(kept_idx, dtype=np.int64)]
            x = (kept ^ np.uint64(h)).view(np.uint8).reshape(-1, 8)
            dist = _PC[x].sum(axis=1)
            if int(dist.min()) <= HAMMING_MAX:
                remove.add(p)
                continue
        kept_idx.append(i)
    return remove


def cctv_thin_groups(all_imgs, pattern):
    """all_imgs: list of (cf, iid, fn, p, nann). Group by regex match on filename;
    keep the frame with most annotations per group. Returns set of file paths to remove."""
    import re as _re
    groups = defaultdict(list)
    for t in all_imgs:
        m = _re.match(pattern, t[2])
        key = m.group(1) if m else t[2]
        groups[key].append(t)
    remove = set()
    for key, members in groups.items():
        if len(members) > 1:
            keep = max(members, key=lambda t: t[4])
            for t in members:
                if t is not keep:
                    remove.add(t[3])
    return remove


def annotation_signature(boxes):
    """Coarse signature of an image's boxes: class + bbox rounded to a 5%
    grid. Two frames with the same signature carry the same training signal
    for detection; different signatures mean different occupancy/layout."""
    sig = []
    for cls, (x, y, w, h) in boxes:
        sig.append((cls, round(x / 0.05), round(y / 0.05),
                    round(w / 0.05), round(h / 0.05)))
    return tuple(sorted(sig))


def clean_coco(d, dry_run, cctv_pattern=None, keep_label_variants=False):
    report = {"format": "coco", "corrupt": [], "duplicates": [], "no_annotations": [], "missing_file": []}
    coco_files = sorted(glob.glob(os.path.join(d, "*/_annotations.coco.json")))
    all_imgs = []  # (split_dir, img_id, file_name, abs_path)
    for cf in coco_files:
        j = json.load(open(cf))
        split_dir = os.path.dirname(cf)
        ann_count = defaultdict(int)
        boxes_by_img = defaultdict(list)
        cats = {c["id"]: c["name"] for c in j["categories"]}
        for a in j["annotations"]:
            ann_count[a["image_id"]] += 1
            x, y, w, h = a["bbox"]
            iw, ih = 1, 1
            boxes_by_img[a["image_id"]].append(
                (cats.get(a["category_id"], "?"), (x, y, w, h)))
        dims = {i["id"]: (i.get("width") or 1, i.get("height") or 1)
                for i in j["images"]}
        for im in j["images"]:
            p = os.path.join(split_dir, im["file_name"])
            iw, ih = dims[im["id"]]
            norm = [(c, (x / iw, y / ih, w / iw, h / ih))
                    for c, (x, y, w, h) in boxes_by_img.get(im["id"], [])]
            all_imgs.append((cf, im["id"], im["file_name"], p,
                             ann_count.get(im["id"], 0),
                             annotation_signature(norm)))
    # 1. corrupt / missing
    ok = []
    for cf, iid, fn, p, nann, sig in all_imgs:
        if not os.path.exists(p):
            report["missing_file"].append(fn)
            continue
        try:
            with Image.open(p) as im:
                im.load()
        except Exception:
            report["corrupt"].append(fn)
            continue
        ok.append((cf, iid, fn, p, nann, sig))
    # 1b. CCTV thinning (optional): 1 frame per timestamp group
    thin_remove = set()
    if cctv_pattern:
        thin_remove = cctv_thin_groups(ok, cctv_pattern)
        report["cctv_thinned"] = [os.path.basename(p) for p in sorted(thin_remove)]
        ok = [t for t in ok if t[3] not in thin_remove]
    else:
        report["cctv_thinned"] = []
    # 2. duplicates (across all splits)
    ok_sorted = sorted(ok, key=lambda t: t[3])
    ph = [(t[3], dhash(t[3])) for t in ok_sorted]
    ph = [(p, h) for p, h in ph if h is not None]
    if keep_label_variants:
        # Only drop a near-duplicate when a kept image has BOTH a similar
        # hash AND the same annotation signature (same training signal).
        sig_by_path = {t[3]: t[5] for t in ok_sorted}
        hashes = {p: h for p, h in ph}
        kept = []  # (path, hash, sig)
        dup_paths = set()
        for p, h in ph:
            s = sig_by_path.get(p)
            if any(hamming(h, kh) <= HAMMING_MAX and s == ks
                   for _, kh, ks in kept):
                dup_paths.add(p)
            else:
                kept.append((p, h, s))
    else:
        dup_paths = find_dupes(ph)
    # 3. no annotations
    remove_ids = {}  # coco file -> set of image ids to drop
    for cf, iid, fn, p, nann, sig in ok:
        if p in dup_paths:
            report["duplicates"].append(fn)
            remove_ids.setdefault(cf, set()).add(iid)
        elif nann == 0:
            report["no_annotations"].append(fn)
            remove_ids.setdefault(cf, set()).add(iid)
    for cf, iid, fn, p, nann, sig in all_imgs:
        if fn in report["corrupt"] or fn in report["missing_file"] or p in thin_remove:
            remove_ids.setdefault(cf, set()).add(iid)
    if not dry_run:
        # delete image files
        for cf, iid, fn, p, nann, sig in all_imgs:
            if iid in remove_ids.get(cf, set()) and os.path.exists(p):
                os.remove(p)
        # prune JSONs
        for cf in coco_files:
            drop = remove_ids.get(cf, set())
            if not drop:
                continue
            j = json.load(open(cf))
            j["images"] = [i for i in j["images"] if i["id"] not in drop]
            j["annotations"] = [a for a in j["annotations"] if a["image_id"] not in drop]
            json.dump(j, open(cf, "w"))
    report["kept_images"] = len(ok) - len(report["duplicates"]) - len(report["no_annotations"])
    report["total_images_before"] = len(all_imgs)
    return report


def clean_yolo(d, dry_run):
    report = {"format": "yolo", "corrupt": [], "duplicates": [], "no_annotations": [], "missing_file": []}
    imgs = sorted(glob.glob(os.path.join(d, "**/*.jpg"), recursive=True) +
                  glob.glob(os.path.join(d, "**/*.jpeg"), recursive=True) +
                  glob.glob(os.path.join(d, "**/*.png"), recursive=True))
    # label file: same stem, .txt, either beside image or in a labels/ dir
    def label_for(p):
        stem = os.path.splitext(p)[0]
        for cand in (stem + ".txt",
                     os.path.join(os.path.dirname(os.path.dirname(p)), "labels",
                                  os.path.basename(stem) + ".txt"),
                     os.path.join(os.path.dirname(p), "labels",
                                  os.path.basename(stem) + ".txt")):
            if os.path.exists(cand):
                return cand
        return None
    ok = []
    for p in imgs:
        try:
            with Image.open(p) as im:
                im.load()
        except Exception:
            report["corrupt"].append(p)
            continue
        lab = label_for(p)
        nann = 0
        if lab:
            nann = len([l for l in open(lab) if l.strip()])
        ok.append((p, lab, nann))
    ph = [(p, dhash(p)) for p, _, _ in ok]
    ph = [(p, h) for p, h in ph if h is not None]
    dup_paths = find_dupes(ph)
    to_remove = []
    for p, lab, nann in ok:
        if p in dup_paths:
            report["duplicates"].append(p)
            to_remove.append((p, lab))
        elif nann == 0:
            report["no_annotations"].append(p)
            to_remove.append((p, lab))
    if not dry_run:
        for p, lab in to_remove:
            os.remove(p)
            if lab and os.path.exists(lab):
                os.remove(lab)
        for p in report["corrupt"]:
            if os.path.exists(p):
                os.remove(p)
                lab = label_for(p)
                if lab and os.path.exists(lab):
                    os.remove(lab)
    report["kept_images"] = len(ok) - len(report["duplicates"]) - len(report["no_annotations"])
    report["total_images_before"] = len(imgs)
    return report


def main():
    d = sys.argv[1].rstrip("/")
    dry_run = "--dry-run" in sys.argv
    cctv_pattern = None
    keep_label_variants = "--keep-label-variants" in sys.argv
    for a in sys.argv:
        if a.startswith("--cctv="):
            cctv_pattern = a.split("=", 1)[1]
    name = os.path.basename(d)
    if glob.glob(os.path.join(d, "*/_annotations.coco.json")):
        report = clean_coco(d, dry_run, cctv_pattern, keep_label_variants)
    else:
        report = clean_yolo(d, dry_run)
    report["dataset"] = name
    report["dry_run"] = dry_run
    out = os.path.join(os.path.dirname(d), f"{name}.clean-report.json")
    if not dry_run:
        json.dump(report, open(out, "w"), indent=1)
    print(json.dumps({k: (len(v) if isinstance(v, list) else v)
                      for k, v in report.items()}, indent=1))


if __name__ == "__main__":
    main()
