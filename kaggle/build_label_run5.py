#!/usr/bin/env python3
"""Build the TS1 RUN-5 teacher-labeling Kaggle notebook + metadata.

Labels the 2,613 run-5 raw frames with Grounding DINO-tiny (Apache-2.0)
on a Kaggle T4, then cleans with the run-3 rules (score>=0.30, drop table
zones >25% frame, per-class NMS 0.5). Output: labels_raw.json +
labels_clean.json + labels_stats.json (kernel output dataset, consumed by
the run-5 merge kernel).

Frames come from the private Kaggle dataset
zainislamicstudio/ts1-run5-raw-frames as split tar parts
(frames.tar.part*) — the kernel cats + extracts them (flat layout: 2,613
jpgs + frames_manifest.json, stream values are short keys).
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "label-run5")
os.makedirs(OUT_DIR, exist_ok=True)

CODE_DIR = os.path.join(os.path.dirname(HERE), "run5-code")
with open(os.path.join(CODE_DIR, "label_frames_run5.py")) as f:
    LABEL_SRC = f.read()
with open(os.path.join(CODE_DIR, "clean_labels_run5.py")) as f:
    CLEAN_SRC = f.read()

DATASET = "zainislamicstudio/ts1-run5-raw-frames"
N_FRAMES = 2613

SETUP_SHELL = [
    "!nvidia-smi --query-gpu=name,memory.total --format=csv\n",
    "!python -c \"import torch; print('torch', torch.__version__, "
    "'cuda:', torch.cuda.is_available())\"\n",
    "!pip install -q \"transformers>=4.48\" timm\n",
    "!python -c \"import transformers; print('transformers', "
    "transformers.__version__)\"\n",
    "!echo '=== input tree ==='; find /kaggle/input -maxdepth 3 "
    "2>/dev/null | head -20; df -h /kaggle/working | tail -1\n",
]

SETUP_PY = [
    "import glob, json, os, subprocess\n",
    "\n",
    "# 1) extract the split tar parts (cat in sorted order, tar -xf)\n",
    "cands = [\n",
    "    \"/kaggle/input/ts1-run5-raw-frames\",\n",
    "    \"/kaggle/input/datasets/zainislamicstudio/ts1-run5-raw-frames\",\n",
    "]\n",
    "inp = next((c for c in cands if os.path.isdir(c)), None)\n",
    "assert inp, \"ts1-run5-raw-frames mount not found\"\n",
    "parts = sorted(glob.glob(os.path.join(inp, \"*.part*\")))\n",
    "assert parts, f\"no .part files under {inp}: \" + str(os.listdir(inp))\n",
    "print(f\"[setup] parts: {len(parts)} files, \"\n",
    "      f\"{sum(os.path.getsize(p) for p in parts)/1e6:.0f} MB\")\n",
    "os.makedirs(\"/kaggle/working/frames_data\", exist_ok=True)\n",
    "cat = subprocess.Popen([\"cat\"] + parts, stdout=subprocess.PIPE)\n",
    "tar = subprocess.run([\"tar\", \"-xf\", \"-\", \"-C\",\n",
    "                      \"/kaggle/working/frames_data\"],\n",
    "                     stdin=cat.stdout, capture_output=True, text=True,\n",
    "                     timeout=1800)\n",
    "cat.wait()\n",
    "assert cat.returncode == 0 and tar.returncode == 0, (\n",
    "    f\"extract failed: cat={cat.returncode} tar={tar.returncode} \"\n",
    "    f\"{tar.stderr[-500:]}\")\n",
    "print(\"[setup] extracted OK\")\n",
    "\n",
    "# 2) find frames_manifest.json (flat layout: jpgs + manifest together)\n",
    "r = subprocess.run([\"find\", \"/kaggle/working/frames_data\", \"-name\",\n",
    "                    \"frames_manifest.json\"], capture_output=True,\n",
    "                   text=True, timeout=120)\n",
    "hits = [h.strip() for h in r.stdout.splitlines() if h.strip()]\n",
    "assert len(hits) == 1, f\"frames_manifest.json hits: {hits}\"\n",
    "root = os.path.dirname(hits[0])\n",
    "man_path = hits[0]\n",
    "# frames live beside the manifest OR in a frames/ subdir (tar layout)\n",
    "jpgs = [f for f in os.listdir(root) if f.endswith(\".jpg\")]\n",
    "frames_dir = root\n",
    "if not jpgs and os.path.isdir(os.path.join(root, \"frames\")):\n",
    "    frames_dir = os.path.join(root, \"frames\")\n",
    "    jpgs = [f for f in os.listdir(frames_dir) if f.endswith(\".jpg\")]\n",
    f"print(f\"[setup] frames dir: {{frames_dir}} ({{len(jpgs)}} jpgs)\")\n",
    f"assert len(jpgs) == {N_FRAMES}, f\"frames {{len(jpgs)}} != {N_FRAMES}\"\n",
    "with open(man_path) as f:\n",
    "    man = json.load(f)\n",
    f"assert len(man) == {N_FRAMES}, f\"manifest {{len(man)}} != {N_FRAMES}\"\n",
    "streams = sorted({v.get('stream', '?') for v in man.values()})\n",
    "print(f\"[setup] manifest OK: {len(man)} entries, streams={streams}\")\n",
    "os.environ[\"FRAMES_DIR\"] = frames_dir\n",
    "os.environ[\"MANIFEST\"] = man_path\n",
    "print(\"[setup] frames OK — ready to label\")\n",
]

WRITEFILE_LABEL = ["%%writefile /kaggle/working/label_frames_run5.py\n"] + \
    LABEL_SRC.splitlines(keepends=True)
WRITEFILE_CLEAN = ["%%writefile /kaggle/working/clean_labels_run5.py\n"] + \
    CLEAN_SRC.splitlines(keepends=True)

RUN_LABEL = [
    "import subprocess, sys, os\n",
    "subprocess.run([sys.executable, \"/kaggle/working/label_frames_run5.py\",\n",
    "    \"--frames-dir\", os.environ[\"FRAMES_DIR\"],\n",
    "    \"--manifest\", os.environ[\"MANIFEST\"],\n",
    "    \"--out\", \"/kaggle/working/labels_raw.json\",\n",
    "    \"--stats-out\", \"/kaggle/working/labels_stats.json\"],\n",
    "    cwd=\"/kaggle/working\", check=True)\n",
]

RUN_CLEAN = [
    "import subprocess, sys\n",
    "subprocess.run([sys.executable, \"/kaggle/working/clean_labels_run5.py\",\n",
    "    \"--in\", \"/kaggle/working/labels_raw.json\",\n",
    "    \"--out\", \"/kaggle/working/labels_clean.json\"],\n",
    "    cwd=\"/kaggle/working\", check=True)\n",
]

SUMMARY_CELL = [
    "!ls -lh /kaggle/working/*.json && echo '--- stats ---' && "
    "cat /kaggle/working/labels_stats.json\n",
]

nb = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# TS1 run-5 teacher labeling — Grounding DINO-tiny (Kaggle T4)\n",
                "Auto-labels the 2,613 run-5 raw frames (1,890 new stream "
                "frames + 723 Supladoz base) for run-5 training. Teacher: "
                "IDEA-Research/grounding-dino-tiny (Apache-2.0), 3 separate "
                "class passes, threshold 0.15, 2x2 slicing on the table pass "
                "for dense streams (marunuma, banyan, snooks, sharkys, "
                "foodhaus_bl). Output: labels_raw.json + labels_clean.json "
                "(score>=0.30, no table zones >25%, per-class NMS 0.5) + "
                "labels_stats.json. No training here.\n",
            ],
            "execution_count": None,
            "outputs": [],
        },
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": SETUP_SHELL},
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": SETUP_PY},
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": WRITEFILE_LABEL},
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": WRITEFILE_CLEAN},
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": RUN_LABEL},
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": RUN_CLEAN},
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
    "code_file": "label.ipynb",
    "dataset_sources": [DATASET],
    "enable_gpu": True,
    "enable_internet": True,
    "id": "zainislamicstudio/ts1-run5-teacher-labels-grounding-dino",
    "is_private": True,
    "kernel_type": "notebook",
    "language": "python",
    "title": "TS1 run5 teacher labels (Grounding DINO)",
}

with open(os.path.join(OUT_DIR, "label.ipynb"), "w") as f:
    json.dump(nb, f)
with open(os.path.join(OUT_DIR, "kernel-metadata.json"), "w") as f:
    json.dump(metadata, f)
print(f"wrote {OUT_DIR}/label.ipynb + kernel-metadata.json")
