#!/usr/bin/env python3
"""Merge run-5 training data into COCO 2017 annotation files (incremental).

Base = ts1-run3-data's merged annotations (COCO + TableMate + run-3
teacher labels: train 121,877 imgs / 890,524 anns; val 5,542 / 40,971).
Appends the run-5 pool on top with fresh ids above the base max:
  - 28 public datasets + OID V7 (COCO JSONs, remapped via classmap-run5.json)
  - run-5 teacher labels (labels_clean.json, Grounding DINO, 2,613 frames)

Splits: datasets with valid/test splits -> train->train, valid+test->val;
train-only datasets -> deterministic 90/10 split by sorted filename;
OID train->train, validation->val; teacher 85/15 temporal per stream.
Images with zero kept boxes are dropped (no training signal).
File-name clashes are auto-prefixed with the source name (asserted unique).

Outputs: merged_annotations/instances_{train,val}2017.json,
extra_images/{train2017,val2017}/ (run-3 extras COPIED + run-5 extras),
manifest.json (per-source per-split per-class counts + licenses).
"""
import argparse
import json
import os
import shutil
from collections import Counter

CATS = [
    {"id": 1, "name": "person", "supercategory": "person"},
    {"id": 62, "name": "chair", "supercategory": "furniture"},
    {"id": 67, "name": "dining table", "supercategory": "furniture"},
]
TRAIN_ONLY_SPLIT = 0.90  # train-only datasets: 90% train / 10% val
TEACHER_TRAIN_FRAC = 0.85


def load_json(path):
    with open(path) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run3-data", required=True,
                    help="ts1-run3-data mount (merged_annotations/ + extra_images/)")
    ap.add_argument("--labeled", required=True,
                    help="extracted ts1-run5-labeled root (datasets/ dir)")
    ap.add_argument("--classmap", required=True)
    ap.add_argument("--teacher-labels", required=True,
                    help="labels_clean.json from the run-5 label kernel")
    ap.add_argument("--teacher-frames", required=True,
                    help="extracted ts1-run5-raw-frames dir (flat jpgs)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    classmap = load_json(args.classmap)
    excluded = set(classmap.get("_excluded_datasets", {}).keys())

    merged = {}
    for split in ("train", "val"):
        merged[split] = load_json(os.path.join(
            args.run3_data, "merged_annotations",
            f"instances_{split}2017.json"))
    base = {s: {"images": len(merged[s]["images"]),
                "annotations": len(merged[s]["annotations"])}
            for s in ("train", "val")}
    print(f"base run-3 merged: train {base['train']}, val {base['val']}")

    max_img = max(im["id"] for s in merged.values() for im in s["images"])
    max_ann = max(a["id"] for s in merged.values() for a in s["annotations"])
    img_counter = max_img + 1
    ann_counter = max_ann + 1
    print(f"new ids from image {img_counter}, ann {ann_counter}")

    coco_names = {im["file_name"] for s in merged.values()
                  for im in s["images"]}
    counts = Counter()
    dropped_empty = Counter()

    def add_images(split, images, anns, img_src_dir, source, remap=None):
        """remap: {old_cat_id: new_cat_id or None to drop} or None (keep)."""
        nonlocal img_counter, ann_counter
        id_map = {}
        out_img_dir = os.path.join(args.out, "extra_images",
                                   f"{split}2017")
        os.makedirs(out_img_dir, exist_ok=True)
        anns_by_img = {}
        for a in anns:
            if remap is not None:
                new_cat = remap.get(a["category_id"])
                if new_cat is None:
                    continue
                a = dict(a, category_id=new_cat)
            x, y, w, h = a["bbox"]
            if w < 2 or h < 2 or a.get("iscrowd", 0):
                continue
            anns_by_img.setdefault(a["image_id"], []).append(a)
        n_img = n_ann = 0
        for im in images:
            kept = anns_by_img.get(im["id"])
            if not kept:
                dropped_empty[source] += 1
                continue
            fn = im["file_name"]
            if fn in coco_names:  # auto-prefix on clash
                fn = f"{source}__{fn}"
                assert fn not in coco_names, f"clash even prefixed: {fn}"
            coco_names.add(fn)
            new_id = img_counter
            img_counter += 1
            id_map[im["id"]] = new_id
            merged[split]["images"].append({
                "id": new_id, "file_name": fn,
                "width": im["width"], "height": im["height"]})
            src = os.path.join(img_src_dir, im["file_name"])
            if not os.path.exists(src):
                raise SystemExit(f"missing image file: {src}")
            shutil.copy2(src, os.path.join(out_img_dir, fn))
            n_img += 1
            for a in kept:
                x, y, w, h = a["bbox"]
                merged[split]["annotations"].append({
                    "id": ann_counter, "image_id": new_id,
                    "category_id": a["category_id"],
                    "bbox": [x, y, w, h],
                    "area": w * h, "iscrowd": 0})
                ann_counter += 1
                n_ann += 1
                counts[(source, split, a["category_id"])] += 1
        print(f"{source} -> {split}: {n_img} images, {n_ann} anns kept")
        return n_img, n_ann

    # 0) carry over run-3 extra images (base annotations reference them)
    for split in ("train", "val"):
        src = os.path.join(args.run3_data, "extra_images", f"{split}2017")
        dst = os.path.join(args.out, "extra_images", f"{split}2017")
        shutil.copytree(src, dst, dirs_exist_ok=True)
        n = len([f for f in os.listdir(dst) if f.endswith(".jpg")])
        print(f"run-3 extra_images {split}: {n} files carried over")

    # 1) 28 datasets + OID
    datasets_root = os.path.join(args.labeled, "datasets")
    if not os.path.isdir(datasets_root):
        # tar may have been created with datasets/ as the top dir already
        datasets_root = args.labeled
    for ds in sorted(os.listdir(datasets_root)):
        ds_dir = os.path.join(datasets_root, ds)
        if not os.path.isdir(ds_dir):
            continue
        if ds in excluded:
            print(f"{ds}: EXCLUDED ({classmap['_excluded_datasets'][ds][:60]}...)")
            continue
        cmap = classmap.get(ds)
        if cmap is None:
            raise SystemExit(f"no classmap entry for dataset: {ds}")
        # find split JSONs: <split>/_annotations.coco.json
        split_jsons = {}
        for sub in sorted(os.listdir(ds_dir)):
            jf = os.path.join(ds_dir, sub, "_annotations.coco.json")
            if os.path.isfile(jf):
                split_jsons[sub] = jf
        if not split_jsons:
            raise SystemExit(f"no COCO JSONs found in {ds_dir}")
        has_val = any(s in split_jsons for s in ("valid", "test", "validation"))
        for sub, jf in sorted(split_jsons.items()):
            d = load_json(jf)
            id2name = {c["id"]: c["name"] for c in d["categories"]}
            # Only categories actually used in this split need a mapping:
            # Roboflow JSONs list project-level categories (e.g. the project
            # name itself, 'waiter', 'plate') that have ZERO annotations here.
            # Requiring a mapping for them SystemExits on a category that
            # contributes nothing (this killed merge v1 at
            # abhirams-table-occupancy 'Table-Occupancy').
            used_cids = {a["category_id"] for a in d["annotations"]}
            remap = {}
            for cid, name in id2name.items():
                if cid not in used_cids:
                    continue
                entry = cmap.get(name)
                if entry is None:
                    raise SystemExit(
                        f"{ds}: category {name!r} missing from classmap")
                remap[cid] = entry["coco_id"]
            img_dir = os.path.join(ds_dir, sub)
            if has_val:
                split = "train" if sub == "train" else "val"
                add_images(split, d["images"], d["annotations"], img_dir,
                           ds, remap)
            else:
                # train-only dataset: deterministic 90/10 by filename
                imgs = sorted(d["images"], key=lambda im: im["file_name"])
                cut = int(len(imgs) * TRAIN_ONLY_SPLIT)
                anns_by_img = {}
                for a in d["annotations"]:
                    anns_by_img.setdefault(a["image_id"], []).append(a)
                for split, part in (("train", imgs[:cut]),
                                    ("val", imgs[cut:])):
                    part_anns = [a for im in part
                                 for a in anns_by_img.get(im["id"], [])]
                    add_images(split, part, part_anns, img_dir, ds, remap)

    # 2) run-5 teacher labels: 85/15 temporal split per stream
    d = load_json(args.teacher_labels)
    by_stream = {}
    for im in d["images"]:
        by_stream.setdefault(im.get("stream", "?"), []).append(im)
    anns_by_img = {}
    for a in d["annotations"]:
        anns_by_img.setdefault(a["image_id"], []).append(a)
    for stream, imgs in sorted(by_stream.items()):
        imgs.sort(key=lambda im: im["file_name"])
        cut = int(len(imgs) * TEACHER_TRAIN_FRAC)
        for split, part in (("train", imgs[:cut]), ("val", imgs[cut:])):
            part_anns = [a for im in part
                         for a in anns_by_img.get(im["id"], [])]
            add_images(split, part, part_anns, args.teacher_frames,
                       f"teacher:{stream}")

    ann_dir = os.path.join(args.out, "merged_annotations")
    os.makedirs(ann_dir, exist_ok=True)
    totals = {}
    for split in ("train", "val"):
        with open(os.path.join(ann_dir,
                               f"instances_{split}2017.json"), "w") as f:
            json.dump(merged[split], f)
        totals[split] = {"images": len(merged[split]["images"]),
                         "annotations": len(merged[split]["annotations"])}
        print(f"merged {split}: {totals[split]}")
    manifest = {
        "base_run3": base,
        "merged_totals": totals,
        "extra_counts": {f"{src}|{split}|cat{cat}": n
                         for (src, split, cat), n in sorted(counts.items())},
        "dropped_empty_images": dict(dropped_empty),
        "excluded_datasets": {k: v for k, v in
                              classmap.get("_excluded_datasets", {}).items()},
        "licenses": {
            "coco": "CC BY 4.0 (annotations) + Flickr Terms (images)",
            "run3_tablemate_teacher": "see run-3 DATA-LICENSES.md",
            "run5_28_datasets": "CC BY 4.0 (all 28)",
            "run5_oid": "images CC BY 2.0 (attribution in oid attribution.json); annotations CC BY 4.0",
            "run5_teacher": "Grounding DINO-tiny (Apache-2.0) labels; human eye-check done pre-merge",
        },
    }
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print("manifest written")


if __name__ == "__main__":
    main()
