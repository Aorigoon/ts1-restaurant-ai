#!/usr/bin/env python3
"""Build the TS1 teacher-labeling Kaggle notebook (label.ipynb) + metadata.

Labels dinner-rush frames with Grounding DINO-tiny (Apache-2.0) on a Kaggle
T4: 3 separate class passes (dining table ./chair ./person .), 2x2 slicing
on the table pass for dense Marunuma frames, COCO-format output matching
train.py (person=1, chair=62, dining table=67).

Frames come from the private Kaggle dataset zainislamicstudio/ts1-dinner-frames
(mounted input). The labeling script is embedded via %%writefile from
run3-data/teacher-labels/label_frames.py (local source of truth).
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "label")
os.makedirs(OUT_DIR, exist_ok=True)

LABEL_PY = os.path.join(
    os.path.dirname(HERE), "run3-data", "teacher-labels", "label_frames.py")
with open(LABEL_PY) as f:
    LABEL_SRC = f.read()

DATASET = "zainislamicstudio/ts1-dinner-frames"

SETUP_SHELL = [
    "!nvidia-smi --query-gpu=name,memory.total --format=csv\n",
    "!python -c \"import torch; print('torch', torch.__version__, "
    "'cuda:', torch.cuda.is_available())\"\n",
    # Grounding DINO native support needs transformers >= 4.48; the label
    # script introspects the post-process signature (4.x vs 5.x).
    # pip skips if already satisfied. Runs as a fresh process later, so
    # no kernel restart is needed after an upgrade.
    "!pip install -q \"transformers>=4.48\" timm\n",
    "!python -c \"import transformers; print('transformers', "
    "transformers.__version__)\"\n",
    "!echo '=== input tree ==='; find /kaggle/input -maxdepth 3 "
    "2>/dev/null | head -20\n",
]

SETUP_PY = [
    "import json, os, subprocess\n",
    "\n",
    "# discover frames dataset root (flat vs datasets/<owner>/ layout)\n",
    "cands = [\n",
    "    \"/kaggle/input/ts1-dinner-frames\",\n",
    "    \"/kaggle/input/datasets/zainislamicstudio/ts1-dinner-frames\",\n",
    "]\n",
    "root = None\n",
    "for c in cands:\n",
    "    if os.path.exists(os.path.join(c, \"frames_manifest.json\")):\n",
    "        root = c\n",
    "        break\n",
    "if root is None:\n",
    "    r = subprocess.run([\"find\", \"/kaggle/input\", \"-name\", "
    "\"frames_manifest.json\"], capture_output=True, text=True, timeout=120)\n",
    "    hits = [h.strip() for h in r.stdout.splitlines() if h.strip()]\n",
    "    assert hits, \"frames_manifest.json not found under /kaggle/input\"\n",
    "    root = os.path.dirname(hits[0])\n",
    "print(f\"[setup] frames root: {root}\")\n",
    "frames_dir = os.path.join(root, \"frames\")\n",
    "n = len([f for f in os.listdir(frames_dir) if f.endswith('.jpg')])\n",
    "print(f\"[setup] frames: {n}\")\n",
    "assert n >= 100, f\"too few frames: {n}\"\n",
    "with open(os.path.join(root, \"frames_manifest.json\")) as f:\n",
    "    man = json.load(f)\n",
    "print(f\"[setup] manifest entries: {len(man)}\")\n",
    "assert len(man) == n, \"manifest/frames mismatch\"\n",
    "print(\"[setup] frames OK — ready to label\")\n",
]

WRITEFILE = ["%%writefile /kaggle/working/label_frames.py\n"] + \
    LABEL_SRC.splitlines(keepends=True)

# Run via subprocess with check=True (not a `!` shell line): a `!` command's
# nonzero exit does NOT fail the notebook, so v1 crashed inside
# label_frames.py yet Kaggle reported COMPLETE with no output files.
# check=True raises on failure -> honest FAILED status.
RUN_CELL = [
    "import subprocess, sys, os\n",
    "subprocess.run([sys.executable, \"/kaggle/working/label_frames.py\",\n",
    "    \"--frames-dir\", os.environ[\"FRAMES_DIR\"],\n",
    "    \"--manifest\", os.environ[\"MANIFEST\"],\n",
    "    \"--out\", \"/kaggle/working/labels_raw.json\",\n",
    "    \"--stats-out\", \"/kaggle/working/labels_stats.json\"],\n",
    "    cwd=\"/kaggle/working\", check=True)\n",
]

# The run cell needs FRAMES_DIR/MANIFEST as env vars — set them in setup.
SETUP_PY += [
    "os.environ[\"FRAMES_DIR\"] = frames_dir\n",
    "os.environ[\"MANIFEST\"] = os.path.join(root, \"frames_manifest.json\")\n",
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
                "# TS1 teacher labeling — Grounding DINO-tiny (Kaggle T4)\n",
                "Auto-labels dinner-rush restaurant frames for run 3 training. "
                "Teacher: IDEA-Research/grounding-dino-tiny (Apache-2.0), 3 "
                "separate class passes (`dining table .`, `chair .`, "
                "`person .`), threshold 0.15, 2x2 slicing on the table pass "
                "for dense Marunuma frames, IoU>0.5 dedupe. Output: COCO JSON "
                "(person=1, chair=62, dining table=67) — RAW labels, human "
                "verification is a separate next step. No training here.\n",
            ],
            "execution_count": None,
            "outputs": [],
        },
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": SETUP_SHELL},
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": SETUP_PY},
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": WRITEFILE},
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": RUN_CELL},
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
    # NOTE: Kaggle slugs a kernel from its TITLE, not from this id — v1 push
    # created the live slug ts1-teacher-labels-grounding-dino from the title
    # "TS1 teacher labels (Grounding DINO)". Pushing with the old id
    # 409-conflicts, so the id here must be the live title-derived slug.
    "id": "zainislamicstudio/ts1-teacher-labels-grounding-dino",
    "is_private": True,
    "kernel_type": "notebook",
    "language": "python",
    "title": "TS1 teacher labels (Grounding DINO)",
}

with open(os.path.join(OUT_DIR, "label.ipynb"), "w") as f:
    json.dump(nb, f)
with open(os.path.join(OUT_DIR, "kernel-metadata.json"), "w") as f:
    json.dump(metadata, f)
print(f"wrote {OUT_DIR}/label.ipynb + kernel-metadata.json")
