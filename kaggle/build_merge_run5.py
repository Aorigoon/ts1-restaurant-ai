#!/usr/bin/env python3
"""Build the TS1 RUN-5 merge Kaggle notebook (CPU kernel) + metadata.

Incremental merge: ts1-run3-data (base) + ts1-run5-labeled (28 datasets +
OID, remapped via classmap-run5.json) + run-5 teacher labels (label kernel
output) + raw frames. Output: ts1-run5-data (merged_annotations +
extra_images + manifest.json), consumed by the run-5 train kernel.

Usage: python3 build_merge_run5.py <label-kernel-output-dataset-slug>
e.g.   python3 build_merge_run5.py zainislamicstudio/ts1-run5-teacher-labels

The setup cell independently recomputes the expected extras from the raw
inputs + classmap and writes expected.json; the verify cell asserts the
merge manifest matches it exactly (the gate that catches silent mapping
or split errors).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "merge-run5")
os.makedirs(OUT_DIR, exist_ok=True)

if len(sys.argv) < 2:
    raise SystemExit("usage: build_merge_run5.py <label-output-dataset-slug>")
LABEL_DATASET = sys.argv[1]
LABEL_MOUNT = LABEL_DATASET.split("/")[-1]  # Kaggle mount dir = dataset name part

CODE_DIR = os.path.join(os.path.dirname(HERE), "run5-code")
with open(os.path.join(CODE_DIR, "merge_run5.py")) as f:
    MERGE_SRC = f.read()
with open(os.path.join(os.path.dirname(HERE), "run5-data",
                       "classmap-run5.json")) as f:
    CLASSMAP_SRC = f.read()

RUN3 = "zainislamicstudio/ts1-run3-data"
LABELED = "zainislamicstudio/ts1-run5-labeled"
FRAMES = "zainislamicstudio/ts1-run5-raw-frames"

SETUP_SHELL = [
    "!df -h /kaggle/working /tmp | tail -3\n",
    "!free -g | head -2\n",
    "!echo '=== input tree ==='; find /kaggle/input -maxdepth 3 "
    "2>/dev/null | head -40\n",
]

WRITEFILE_MERGE = ["%%writefile /kaggle/working/merge_run5.py\n"] + \
    MERGE_SRC.splitlines(keepends=True)
WRITEFILE_CLASSMAP = ["%%writefile /kaggle/working/classmap-run5.json\n"] + \
    CLASSMAP_SRC.splitlines(keepends=True)

SETUP_PY = [
    "import glob, json, os, subprocess\n",
    "from collections import Counter\n",
    "\n",
    "def mount(*names):\n",
    "    cands = []\n",
    "    for n in names:\n",
    "        cands.append(f\"/kaggle/input/{n}\")\n",
    "        cands.append(f\"/kaggle/input/datasets/zainislamicstudio/{n}\")\n",
    "    for c in cands:\n",
    "        if os.path.isdir(c):\n",
    "            return c\n",
    "    return None\n",
    "\n",
    "def extract_parts(mount_dir, dest, label):\n",
    "    # group parts by tar base name (a mount may hold several tars:\n",
    "    # labeled28.tar.part* + oid.tar.part* must NOT be concatenated\n",
    "    # together — extract each tar separately)\n",
    "    import re as _re\n",
    "    groups = {}\n",
    "    for p in sorted(glob.glob(os.path.join(mount_dir, \"*.part*\"))):\n",
    "        base = _re.sub(r\"\\.part.*$\", \"\", os.path.basename(p))\n",
    "        groups.setdefault(base, []).append(p)\n",
    "    assert groups, f\"no .part files under {mount_dir}\"\n",
    "    os.makedirs(dest, exist_ok=True)\n",
    "    for base, parts in sorted(groups.items()):\n",
    "        print(f\"[setup] {label}/{base}: {len(parts)} parts, \"\n",
    "              f\"{sum(os.path.getsize(p) for p in parts)/1e6:.0f} MB\")\n",
    "        cat = subprocess.Popen([\"cat\"] + parts,\n",
    "                               stdout=subprocess.PIPE)\n",
    "        tar = subprocess.run([\"tar\", \"-xf\", \"-\", \"-C\", dest],\n",
    "                             stdin=cat.stdout, capture_output=True,\n",
    "                             text=True, timeout=1800)\n",
    "        cat.wait()\n",
    "        assert cat.returncode == 0 and tar.returncode == 0, \\\n",
    "            f\"{label}/{base} extract failed: {tar.stderr[-300:]}\"\n",
    "    print(f\"[setup] {label} extracted OK\")\n",
    "\n",
    "# 1) run-3 base counts (mandatory gate)\n",
    "run3 = mount(\"ts1-run3-data\")\n",
    "assert run3, \"ts1-run3-data mount not found\"\n",
    "base = {}\n",
    "for s in (\"train\", \"val\"):\n",
    "    with open(os.path.join(run3, \"merged_annotations\",\n",
    "                           f\"instances_{s}2017.json\")) as f:\n",
    "        d = json.load(f)\n",
    "    base[s] = {\"images\": len(d[\"images\"]),\n",
    "               \"annotations\": len(d[\"annotations\"])}\n",
    "    print(f\"[setup] run-3 base {s}: {base[s]}\")\n",
    "assert base[\"train\"] == {\"images\": 121877, \"annotations\": 890524}, "
    "\"run-3 train base wrong\"\n",
    "assert base[\"val\"] == {\"images\": 5542, \"annotations\": 40971}, "
    "\"run-3 val base wrong\"\n",
    "os.environ[\"RUN3\"] = run3\n",
    "\n",
    "# 2) extract labeled pool + raw frames\n",
    "lab = mount(\"ts1-run5-labeled\")\n",
    "assert lab, \"ts1-run5-labeled mount not found\"\n",
    "extract_parts(lab, \"/kaggle/working/labeled\", \"labeled\")\n",
    "frm = mount(\"ts1-run5-raw-frames\")\n",
    "assert frm, \"ts1-run5-raw-frames mount not found\"\n",
    "extract_parts(frm, \"/kaggle/working/frames_data\", \"frames\")\n",
    "\n",
    "# 3) teacher labels from the filtered-labels dataset\n",
    "lbl = mount(\"" + LABEL_MOUNT + "\")\n",
    "assert lbl, \"teacher-labels mount not found\"\n",
    "r = subprocess.run([\"find\", lbl, \"-name\", \"labels_clean.json\"],\n",
    "                   capture_output=True, text=True, timeout=120)\n",
    "hits = [h.strip() for h in r.stdout.splitlines() if h.strip()]\n",
    "assert len(hits) == 1, f\"labels_clean.json hits: {hits}\"\n",
    "os.environ[\"TEACHER_LABELS\"] = hits[0]\n",
    "with open(hits[0]) as f:\n",
    "    tl = json.load(f)\n",
    "print(f\"[setup] teacher labels: {len(tl['images'])} images, \"\n",
    "      f\"{len(tl['annotations'])} boxes\")\n",
    "assert len(tl[\"images\"]) == 2613, \"teacher images != 2613\"\n",
    "\n",
    "# 4) frames root (flat jpgs beside the manifest OR in frames/ subdir)\n",
    "r = subprocess.run([\"find\", \"/kaggle/working/frames_data\", \"-name\",\n",
    "                    \"frames_manifest.json\"], capture_output=True,\n",
    "                   text=True, timeout=120)\n",
    "hits = [h.strip() for h in r.stdout.splitlines() if h.strip()]\n",
    "assert len(hits) == 1, f\"frames_manifest.json hits: {hits}\"\n",
    "froot = os.path.dirname(hits[0])\n",
    "if not [f for f in os.listdir(froot) if f.endswith(\".jpg\")] \\\n",
    "        and os.path.isdir(os.path.join(froot, \"frames\")):\n",
    "    froot = os.path.join(froot, \"frames\")\n",
    "n_fr = len([f for f in os.listdir(froot) if f.endswith(\".jpg\")])\n",
    "assert n_fr == 2613, f\"teacher frames {n_fr} != 2613\"\n",
    "os.environ[\"TEACHER_FRAMES\"] = froot\n",
    "\n",
    "# 5) independently recompute expected extras (the verify gate)\n",
    "with open(\"/kaggle/working/classmap-run5.json\") as f:\n",
    "    cm = json.load(f)\n",
    "excluded = set(cm.get(\"_excluded_datasets\", {}).keys())\n",
    "lab_root = \"/kaggle/working/labeled\"\n",
    "ds_root = os.path.join(lab_root, \"datasets\")\n",
    "if not os.path.isdir(ds_root):\n",
    "    ds_root = lab_root\n",
    "exp = {\"train\": Counter(), \"val\": Counter()}\n",
    "exp_img = {\"train\": 0, \"val\": 0}\n",
    "n_ds = 0\n",
    "for ds in sorted(os.listdir(ds_root)):\n",
    "    ds_dir = os.path.join(ds_root, ds)\n",
    "    if not os.path.isdir(ds_dir) or ds in excluded:\n",
    "        continue\n",
    "    n_ds += 1\n",
    "    cmap = cm[ds]\n",
    "    sjs = {}\n",
    "    for sub in sorted(os.listdir(ds_dir)):\n",
    "        jf = os.path.join(ds_dir, sub, \"_annotations.coco.json\")\n",
    "        if os.path.isfile(jf):\n",
    "            sjs[sub] = jf\n",
    "    has_val = any(s in sjs for s in (\"valid\", \"test\", \"validation\"))\n",
    "    for sub, jf in sorted(sjs.items()):\n",
    "        d = json.load(open(jf))\n",
    "        id2name = {c[\"id\"]: c[\"name\"] for c in d[\"categories\"]}\n",
    "        kept = Counter()\n",
    "        per_img = Counter()\n",
    "        for a in d[\"annotations\"]:\n",
    "            cid = cmap[id2name[a[\"category_id\"]]][\"coco_id\"]\n",
    "            if cid is None:\n",
    "                continue\n",
    "            x, y, w, h = a[\"bbox\"]\n",
    "            if w < 2 or h < 2 or a.get(\"iscrowd\", 0):\n",
    "                continue\n",
    "            kept[cid] += 1\n",
    "            per_img[a[\"image_id\"]] += 1\n",
    "        if has_val:\n",
    "            split = \"train\" if sub == \"train\" else \"val\"\n",
    "            exp[split].update(kept)\n",
    "            exp_img[split] += len(per_img)\n",
    "        else:\n",
    "            imgs = sorted(d[\"images\"],\n",
    "                          key=lambda im: im[\"file_name\"])\n",
    "            cut = int(len(imgs) * 0.90)\n",
    "            id2split = {im[\"id\"]: (\"train\" if i < cut else \"val\")\n",
    "                        for i, im in enumerate(imgs)}\n",
    "            for a in d[\"annotations\"]:\n",
    "                cid = cmap[id2name[a[\"category_id\"]]][\"coco_id\"]\n",
    "                if cid is None:\n",
    "                    continue\n",
    "                x, y, w, h = a[\"bbox\"]\n",
    "                if w < 2 or h < 2 or a.get(\"iscrowd\", 0):\n",
    "                    continue\n",
    "                exp[id2split[a[\"image_id\"]]][cid] += 1\n",
    "            for iid in per_img:\n",
    "                exp_img[id2split[iid]] += 1\n",
    "print(f\"[setup] labeled datasets scanned: {n_ds} (expect 28)\")\n",
    "assert n_ds == 28, f\"dataset dirs {n_ds} != 28\"\n",
    "# teacher expected (85/15 per stream, images with >=1 box)\n",
    "by_stream = {}\n",
    "for im in tl[\"images\"]:\n",
    "    by_stream.setdefault(im.get(\"stream\", \"?\"), []).append(im)\n",
    "anns_by_img = {}\n",
    "for a in tl[\"annotations\"]:\n",
    "    anns_by_img.setdefault(a[\"image_id\"], []).append(a)\n",
    "for stream, imgs in sorted(by_stream.items()):\n",
    "    imgs.sort(key=lambda im: im[\"file_name\"])\n",
    "    cut = int(len(imgs) * 0.85)\n",
    "    for split, part in ((\"train\", imgs[:cut]), (\"val\", imgs[cut:])):\n",
    "        for im in part:\n",
    "            aa = [a for a in anns_by_img.get(im[\"id\"], [])\n",
    "                  if a[\"bbox\"][2] >= 2 and a[\"bbox\"][3] >= 2]\n",
    "            if not aa:\n",
    "                continue\n",
    "            exp_img[split] += 1\n",
    "            for a in aa:\n",
    "                exp[split][a[\"category_id\"]] += 1\n",
    "expected = {\n",
    "    \"train\": {\"images\": exp_img[\"train\"],\n",
    "              \"anns\": sum(exp[\"train\"].values()),\n",
    "              \"per_class\": {str(k): v\n",
    "                              for k, v in sorted(exp[\"train\"].items())}},\n",
    "    \"val\": {\"images\": exp_img[\"val\"],\n",
    "            \"anns\": sum(exp[\"val\"].values()),\n",
    "            \"per_class\": {str(k): v\n",
    "                            for k, v in sorted(exp[\"val\"].items())}},\n",
    "}\n",
    "print(f\"[setup] expected extras: {json.dumps(expected)}\")\n",
    "with open(\"/kaggle/working/expected.json\", \"w\") as f:\n",
    "    json.dump(expected, f, indent=2)\n",
    "os.environ[\"LABELED\"] = lab_root\n",
    "print(\"[setup] inputs verified — ready to merge\")\n",
]

RUN_CELL = [
    "import os, subprocess, sys\n",
    "subprocess.run([sys.executable, \"/kaggle/working/merge_run5.py\",\n",
    "    \"--run3-data\", os.environ[\"RUN3\"],\n",
    "    \"--labeled\", os.environ[\"LABELED\"],\n",
    "    \"--classmap\", \"/kaggle/working/classmap-run5.json\",\n",
    "    \"--teacher-labels\", os.environ[\"TEACHER_LABELS\"],\n",
    "    \"--teacher-frames\", os.environ[\"TEACHER_FRAMES\"],\n",
    "    \"--out\", \"/kaggle/working/out\"],\n",
    "    cwd=\"/kaggle/working\", check=True)\n",
]

VERIFY_CELL = [
    "import json, os\n",
    "\n",
    "with open(\"/kaggle/working/expected.json\") as f:\n",
    "    exp = json.load(f)\n",
    "with open(\"/kaggle/working/out/manifest.json\") as f:\n",
    "    man = json.load(f)\n",
    "base = man[\"base_run3\"]\n",
    "for split in (\"train\", \"val\"):\n",
    "    p = f\"/kaggle/working/out/merged_annotations/\" \\\n",
    "        f\"instances_{split}2017.json\"\n",
    "    with open(p) as f:\n",
    "        d = json.load(f)\n",
    "    n_img, n_ann = len(d[\"images\"]), len(d[\"annotations\"])\n",
    "    assert n_img == base[split][\"images\"] + exp[split][\"images\"], \\\n",
    "        f\"{split} images {n_img} != base + expected\"\n",
    "    assert n_ann == base[split][\"annotations\"] + exp[split][\"anns\"], \\\n",
    "        f\"{split} anns {n_ann} != base + expected\"\n",
    "    n_jpg = len([f for f in os.listdir(\n",
    "        f\"/kaggle/working/out/extra_images/{split}2017\")\n",
    "        if f.endswith(\".jpg\")])\n",
    "    run3_extra = 3590 if split == \"train\" else 542\n",
    "    assert n_jpg == run3_extra + exp[split][\"images\"], \\\n",
    "        f\"{split} extra jpgs {n_jpg} != run3 + expected\"\n",
    "    print(f\"[verify] {split}: {n_img} images, {n_ann} anns, \"\n",
    "          f\"{n_jpg} extra jpgs — OK\")\n",
    "# per-class check from the manifest extra_counts\n",
    "for split in (\"train\", \"val\"):\n",
    "    for cat in (\"1\", \"62\", \"67\"):\n",
    "        got = sum(v for k, v in man[\"extra_counts\"].items()\n",
    "                  if k.split(\"|\")[1] == split\n",
    "                  and k.endswith(f\"cat{cat}\"))\n",
    "        want = exp[split][\"per_class\"].get(cat, 0)\n",
    "        assert got == want, \\\n",
    "            f\"{split} cat{cat}: manifest {got} != expected {want}\"\n",
    "print(\"[verify] ALL COUNTS MATCH — merge verified\")\n",
]

SUMMARY_CELL = [
    "!echo '=== output tree ==='; du -sh /kaggle/working/out/* "
    "/kaggle/working/out/*/* 2>/dev/null; ls -lh "
    "/kaggle/working/out/merged_annotations/; cat "
    "/kaggle/working/out/manifest.json | head -40\n",
]

nb = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# TS1 run-5 merge — run-3 base + run-5 pool (CPU kernel)\n",
                "Incremental merge on top of ts1-run3-data: adds the run-5 "
                "labeled pool (28 datasets + OID, remapped via "
                "classmap-run5.json) and the run-5 teacher labels (2,613 "
                "frames). Output ts1-run5-data: merged_annotations + "
                "extra_images + manifest.json. CPU only — no GPU quota. "
                "No training here.\n",
            ],
        },
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": SETUP_SHELL},
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": WRITEFILE_MERGE},
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": WRITEFILE_CLASSMAP},
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": SETUP_PY},
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": RUN_CELL},
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": VERIFY_CELL},
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": SUMMARY_CELL},
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
    },
    "nbformat": 4,
    "nbformat_minor": 4,
}

metadata = {
    "code_file": "merge.ipynb",
    "dataset_sources": [RUN3, LABELED, FRAMES, LABEL_DATASET],
    "enable_gpu": False,
    "enable_internet": True,
    "id": "zainislamicstudio/ts1-run5-merge",
    "is_private": True,
    "kernel_type": "notebook",
    "language": "python",
    "title": "TS1 run5 merge",
}

with open(os.path.join(OUT_DIR, "merge.ipynb"), "w") as f:
    json.dump(nb, f)
with open(os.path.join(OUT_DIR, "kernel-metadata.json"), "w") as f:
    json.dump(metadata, f)
print(f"wrote {OUT_DIR}/merge.ipynb + kernel-metadata.json")
print(f"label dataset: {LABEL_DATASET}")
