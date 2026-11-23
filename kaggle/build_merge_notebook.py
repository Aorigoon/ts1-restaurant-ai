#!/usr/bin/env python3
"""Build the TS1 run-3 merge Kaggle notebook (merge.ipynb) + metadata.

CPU-ONLY kernel (no GPU quota used): merges run-3 extras (TableMate +
clean teacher labels) into COCO 2017 annotation files so train.py needs
no changes. Downloads only the COCO *annotations* zip (~241 MB) — image
zips are NOT needed here (train.py downloads those itself at train time).

Extras come from the private Kaggle dataset
zainislamicstudio/ts1-run3-extras (tablemate-ts1 JSONs, tablemate-images,
teacher/labels.json + teacher/frames). The merge script is embedded via
%%writefile from run3-data/merge_run3.py (local source of truth).

Expected results (verified by local dry run, COCO base on top):
  merged train images = COCO base (118,287) + 3,590 extras
  merged val images   = COCO base (5,000)   + 542 extras
  extra anns delta    = 34,713 (train 30,523 + val 4,190)
The verify cell asserts all of these exactly.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "merge")
os.makedirs(OUT_DIR, exist_ok=True)

MERGE_PY = os.path.join(
    os.path.dirname(HERE), "run3-data", "merge_run3.py")
with open(MERGE_PY) as f:
    MERGE_SRC = f.read()

DATASET = "zainislamicstudio/ts1-run3-extras"

SETUP_SHELL = [
    "!df -h /kaggle/working /tmp | tail -3\n",
    "!free -g | head -2\n",
    "!echo '=== input tree ==='; find /kaggle/input -maxdepth 3 "
    "2>/dev/null | head -30\n",
]

SETUP_PY = [
    "import json, os, subprocess\n",
    "\n",
    "# discover extras dataset root (flat vs datasets/<owner>/ layout)\n",
    "cands = [\n",
    "    \"/kaggle/input/ts1-run3-extras\",\n",
    "    \"/kaggle/input/datasets/zainislamicstudio/ts1-run3-extras\",\n",
    "]\n",
    "root = None\n",
    "for c in cands:\n",
    "    if os.path.exists(os.path.join(c, \"teacher\", \"labels.json\")):\n",
    "        root = c\n",
    "        break\n",
    "if root is None:\n",
    "    r = subprocess.run([\"find\", \"/kaggle/input\", \"-name\", "
    "\"labels.json\", \"-path\", \"*teacher*\"],\n",
    "        capture_output=True, text=True, timeout=120)\n",
    "    hits = [h.strip() for h in r.stdout.splitlines() if h.strip()]\n",
    "    assert hits, \"teacher/labels.json not found under /kaggle/input\"\n",
    "    root = os.path.dirname(os.path.dirname(hits[0]))\n",
    "print(f\"[setup] extras root: {root}\")\n",
    "\n",
    "# verify expected counts (must match the verified local dry run)\n",
    "tm_imgs = tm_anns = 0\n",
    "for s in (\"train\", \"valid\", \"test\"):\n",
    "    with open(os.path.join(root, \"tablemate-ts1\", f\"{s}.json\")) as f:\n",
    "        d = json.load(f)\n",
    "    tm_imgs += len(d[\"images\"])\n",
    "    tm_anns += len(d[\"annotations\"])\n",
    "    n_jpg = len([f for f in os.listdir(\n",
    "        os.path.join(root, \"tablemate-images\", s)) if f.endswith(\".jpg\")])\n",
    "    assert n_jpg == len(d[\"images\"]), f\"tablemate {s} jpg/json mismatch\"\n",
    "assert tm_imgs == 3612 and tm_anns == 29649, "
    "\"tablemate counts wrong: \" f\"{tm_imgs}/{tm_anns}\"\n",
    "print(f\"[setup] tablemate: {tm_imgs} images, {tm_anns} anns OK\")\n",
    "with open(os.path.join(root, \"teacher\", \"labels.json\")) as f:\n",
    "    t = json.load(f)\n",
    "n_fr = len([f for f in os.listdir(os.path.join(root, \"teacher\", "
    "\"frames\")) if f.endswith(\".jpg\")])\n",
    "assert len(t[\"images\"]) == 520 and len(t[\"annotations\"]) == 5064, "
    "\"teacher counts wrong\"\n",
    "assert n_fr == 520, f\"teacher frames: {n_fr}\"\n",
    "print(\"[setup] teacher: 520 images, 5064 anns OK\")\n",
    "os.environ[\"EXTRAS_ROOT\"] = root\n",
    "print(\"[setup] extras OK — ready to merge\")\n",
]

WRITEFILE = ["%%writefile /kaggle/working/merge_run3.py\n"] + \
    MERGE_SRC.splitlines(keepends=True)

DOWNLOAD_CELL = [
    "import json, os, subprocess, urllib.request, zipfile\n",
    "\n",
    "ANN_URL = \"https://images.cocodataset.org/annotations/\"\n",
    "ANN_URL += \"annotations_trainval2017.zip\"\n",
    "os.makedirs(\"/tmp/coco\", exist_ok=True)\n",
    "zip_path = \"/tmp/coco/annotations_trainval2017.zip\"\n",
    "\n",
    "# curl -> wget -> urllib, then the insecure last resort (same fallbacks\n",
    "# as train.py download_file: Kaggle's egress proxy presents a mismatched\n",
    "# cert for images.cocodataset.org, so every verified client fails.\n",
    "# These are public dataset zips; integrity is verified by the zip CRC\n",
    "# check below plus the base-count assertions.)\n",
    "ok = False\n",
    "if os.path.exists(zip_path) and os.path.getsize(zip_path) > 10**6:\n",
    "    ok = True\n",
    "else:\n",
    "    for cmd in ([\"curl\", \"-L\", \"--fail\", \"--retry\", \"3\",\n",
    "                 \"--retry-delay\", \"5\", \"-C\", \"-\", \"-o\", zip_path,\n",
    "                 ANN_URL],\n",
    "                [\"wget\", \"-c\", \"-O\", zip_path, ANN_URL]):\n",
    "        r = subprocess.run(cmd, capture_output=True, text=True,\n",
    "                           timeout=3600)\n",
    "        if r.returncode == 0 and os.path.getsize(zip_path) > 10**6:\n",
    "            ok = True\n",
    "            break\n",
    "        print(f\"[coco] {cmd[0]} failed: {r.stderr.strip()[-200:]}\")\n",
    "    if not ok:\n",
    "        try:\n",
    "            urllib.request.urlretrieve(ANN_URL, zip_path)\n",
    "            ok = os.path.getsize(zip_path) > 10**6\n",
    "        except Exception as e:\n",
    "            print(f\"[coco] urllib failed: {e}\")\n",
    "    if not ok:\n",
    "        # LAST RESORT: insecure download (train.py does the same).\n",
    "        for cmd in ([\"curl\", \"-k\", \"-L\", \"--fail\", \"--retry\", \"3\",\n",
    "                     \"--retry-delay\", \"5\", \"-C\", \"-\", \"-o\", zip_path,\n",
    "                     ANN_URL],\n",
    "                    [\"wget\", \"--no-check-certificate\", \"-c\", \"-O\",\n",
    "                     zip_path, ANN_URL]):\n",
    "            print(f\"[coco] trying insecure {cmd[0]} ...\")\n",
    "            r = subprocess.run(cmd, capture_output=True, text=True,\n",
    "                               timeout=3600)\n",
    "            if r.returncode == 0 and os.path.getsize(zip_path) > 10**6:\n",
    "                ok = True\n",
    "                print(f\"[coco] done (insecure): {cmd[0]}\")\n",
    "                break\n",
    "            print(f\"[coco] insecure {cmd[0]} failed: \"\n",
    "                  f\"{r.stderr.strip()[-200:]}\")\n",
    "assert ok, \"COCO annotations zip download failed\"\n",
    "print(f\"[coco] zip: {os.path.getsize(zip_path) / 1e6:.0f} MB\")\n",
    "\n",
    "with zipfile.ZipFile(zip_path) as z:\n",
    "    assert z.testzip() is None, \"zip integrity check failed\"\n",
    "    z.extractall(\"/tmp/coco\")\n",
    "ann_dir = \"/tmp/coco/annotations\"\n",
    "for s in (\"train\", \"val\"):\n",
    "    assert os.path.exists(os.path.join(ann_dir,\n",
    "        f\"instances_{s}2017.json\")), f\"missing instances_{s}2017.json\"\n",
    "\n",
    "# base COCO counts (independent check before the merge)\n",
    "base = {}\n",
    "for s in (\"train\", \"val\"):\n",
    "    with open(os.path.join(ann_dir, f\"instances_{s}2017.json\")) as f:\n",
    "        d = json.load(f)\n",
    "    base[s] = {\"images\": len(d[\"images\"]),\n",
    "               \"annotations\": len(d[\"annotations\"])}\n",
    "    print(f\"[coco] base {s}: {base[s]['images']} images, \"\n",
    "          f\"{base[s]['annotations']} annotations\")\n",
    "assert base[\"train\"][\"images\"] == 118287, \"train base image count\"\n",
    "assert base[\"val\"][\"images\"] == 5000, \"val base image count\"\n",
    "with open(\"/kaggle/working/base_counts.json\", \"w\") as f:\n",
    "    json.dump(base, f, indent=2)\n",
    "os.environ[\"COCO_ANN\"] = ann_dir\n",
    "print(\"[coco] base counts OK\")\n",
]

# Run via subprocess with check=True (not a `!` shell line): a `!` command's
# nonzero exit does NOT fail the notebook, so a crash would report COMPLETE
# with no output files. check=True raises on failure -> honest FAILED status.
RUN_CELL = [
    "import os, subprocess, sys\n",
    "root = os.environ[\"EXTRAS_ROOT\"]\n",
    "subprocess.run([sys.executable, \"/kaggle/working/merge_run3.py\",\n",
    "    \"--coco-ann\", os.environ[\"COCO_ANN\"],\n",
    "    \"--tablemate-ts1\", os.path.join(root, \"tablemate-ts1\"),\n",
    "    \"--tablemate-img\", os.path.join(root, \"tablemate-images\"),\n",
    "    \"--teacher-dir\", os.path.join(root, \"teacher\"),\n",
    "    \"--out\", \"/kaggle/working/out\"],\n",
    "    cwd=\"/kaggle/working\", check=True)\n",
]

VERIFY_CELL = [
    "import json, os\n",
    "\n",
    "with open(\"/kaggle/working/base_counts.json\") as f:\n",
    "    base = json.load(f)\n",
    "with open(\"/kaggle/working/out/manifest.json\") as f:\n",
    "    man = json.load(f)\n",
    "extra_total = sum(man.values())\n",
    "print(f\"[verify] manifest extra anns total: {extra_total}\")\n",
    "assert extra_total == 34713, f\"manifest total {extra_total} != 34713\"\n",
    "\n",
    "expect = {\"train\": (3590, 30523), \"val\": (542, 4190)}\n",
    "for split, (exp_imgs, exp_anns) in expect.items():\n",
    "    p = f\"/kaggle/working/out/merged_annotations/\" \\\n",
    "        f\"instances_{split}2017.json\"\n",
    "    with open(p) as f:\n",
    "        d = json.load(f)\n",
    "    assert set(d.keys()) >= {\"images\", \"annotations\", \"categories\"}, \\\n",
    "        f\"{split}: missing COCO keys\"\n",
    "    n_img, n_ann = len(d[\"images\"]), len(d[\"annotations\"])\n",
    "    assert n_img == base[split][\"images\"] + exp_imgs, \\\n",
    "        f\"{split} images {n_img} != base + {exp_imgs}\"\n",
    "    assert n_ann == base[split][\"annotations\"] + exp_anns, \\\n",
    "        f\"{split} anns {n_ann} != base + {exp_anns}\"\n",
    "    n_extra_jpg = len([f for f in os.listdir(\n",
    "        f\"/kaggle/working/out/extra_images/{split}2017\")\n",
    "        if f.endswith(\".jpg\")])\n",
    "    assert n_extra_jpg == exp_imgs, \\\n",
    "        f\"{split} extra images {n_extra_jpg} != {exp_imgs}\"\n",
    "    print(f\"[verify] {split}: {n_img} images \"\n",
    "          f\"(base {base[split]['images']} + {exp_imgs}), \"\n",
    "          f\"{n_ann} anns (base {base[split]['annotations']} \"\n",
    "          f\"+ {exp_anns}) — OK\")\n",
    "print(\"[verify] ALL COUNTS MATCH — merge verified\")\n",
]

SUMMARY_CELL = [
    "!echo '=== output tree ==='; du -sh /kaggle/working/out/* "
    "/kaggle/working/out/*/* 2>/dev/null; ls -lh "
    "/kaggle/working/out/merged_annotations/\n",
]

nb = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# TS1 run 3 merge — COCO + TableMate + teacher labels "
                "(CPU kernel)\n",
                "Merges run-3 extras into COCO 2017 annotation files so "
                "`train.py` needs no changes. Extras: TableMate (3,612 real "
                "CCTV restaurant images, 29,649 boxes) + clean teacher "
                "labels (520 dinner-rush frames, 5,064 boxes). Only the "
                "COCO *annotations* zip is downloaded here (~241 MB); image "
                "zips are train.py's job at train time. CPU only — no GPU "
                "quota used. No training here.\n",
            ],
        },
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": SETUP_SHELL},
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": SETUP_PY},
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": WRITEFILE},
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": DOWNLOAD_CELL},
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
    "dataset_sources": [DATASET],
    "enable_gpu": False,
    "enable_internet": True,
    # NOTE: Kaggle slugs a kernel from its TITLE, not from this id (see the
    # labeling kernel: title "TS1 teacher labels (Grounding DINO)" ->
    # slug ts1-teacher-labels-grounding-dino). Title "TS1 run3 merge"
    # slugs to ts1-run3-merge, matching the id here.
    "id": "zainislamicstudio/ts1-run3-merge",
    "is_private": True,
    "kernel_type": "notebook",
    "language": "python",
    "title": "TS1 run3 merge",
}

with open(os.path.join(OUT_DIR, "merge.ipynb"), "w") as f:
    json.dump(nb, f)
with open(os.path.join(OUT_DIR, "kernel-metadata.json"), "w") as f:
    json.dump(metadata, f)
print(f"wrote {OUT_DIR}/merge.ipynb + kernel-metadata.json")
