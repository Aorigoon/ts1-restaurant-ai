#!/usr/bin/env python3
"""Build the TS1 run 2 Kaggle notebook (train.ipynb) + kernel metadata.

Run 2: fresh training of the fixed train.py on Kaggle T4.
COCO 2017 comes from the public dataset awsaf49/coco-2017-dataset
(mounted input — no 40 GB download into the ~20 GB working disk).
The dataset is nested under coco2017/ inside the mount; the notebook
discovers the root (flat or datasets/<owner>/ layout) and symlinks
train2017 / val2017 / annotations into a writable /kaggle/working/coco
(because build_index writes index_*.json into data_dir and /kaggle/input
is read-only).
"""
import json
import os

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run2")
os.makedirs(OUT_DIR, exist_ok=True)

TRAIN_PY_URL = ("https://muse.ai/files/1313848025150940/"
                "28840431935599129/qe9ux0rvqztpriptmydkadd0/train.py")
TRAIN_PY_BYTES = 46347

SETUP_SHELL = [
    "!nvidia-smi --query-gpu=name,memory.total --format=csv\n",
    "!python -c \"import torch; print('torch', torch.__version__, "
    "'cuda:', torch.cuda.is_available())\"\n",
    f"!wget -q \"{TRAIN_PY_URL}\" -O /kaggle/working/train.py\n",
    "!ls -l /kaggle/working/train.py\n",
    "!echo '=== input tree ==='; find /kaggle/input -maxdepth 4 -type d "
    "2>/dev/null | head -30\n",
]

SETUP_PY = [
    "import os, subprocess\n",
    "\n",
    "# 1) train.py size check (fixed script, 46,347 bytes)\n",
    "p = \"/kaggle/working/train.py\"\n",
    f"n = os.path.getsize(p)\n",
    "print(f\"train.py: {n} bytes\")\n",
    f"assert n == {TRAIN_PY_BYTES}, \"train.py size mismatch: %d != "
    f"{TRAIN_PY_BYTES} (wrong version?)\" % n\n",
    "\n",
    "# 2) discover COCO root (mount layout varies: flat vs datasets/<owner>/)\n",
    "cands = [\n",
    "    \"/kaggle/input/coco-2017-dataset/coco2017\",\n",
    "    \"/kaggle/input/datasets/awsaf49/coco-2017-dataset/coco2017\",\n",
    "]\n",
    "root = None\n",
    "for c in cands:\n",
    "    if os.path.exists(os.path.join(c, \"annotations\", "
    "\"instances_train2017.json\")):\n",
    "        root = c\n",
    "        break\n",
    "if root is None:\n",
    "    r = subprocess.run([\"find\", \"/kaggle/input\", \"-name\", "
    "\"instances_train2017.json\"], capture_output=True, text=True, "
    "timeout=300)\n",
    "    hits = [h.strip() for h in r.stdout.splitlines() if h.strip()]\n",
    "    assert hits, \"instances_train2017.json not found anywhere under "
    "/kaggle/input\"\n",
    "    root = os.path.dirname(os.path.dirname(hits[0]))\n",
    "print(f\"[setup] COCO root: {root}\")\n",
    "\n",
    "# 3) writable data dir with symlinks into the read-only mount\n",
    "#    (build_index writes index_*.json into data_dir, so it must be "
    "writable)\n",
    "d = \"/kaggle/working/coco\"\n",
    "os.makedirs(d, exist_ok=True)\n",
    "for name in (\"train2017\", \"val2017\", \"annotations\"):\n",
    "    src = os.path.join(root, name)\n",
    "    dst = os.path.join(d, name)\n",
    "    assert os.path.isdir(src), f\"missing in dataset: {src}\"\n",
    "    if os.path.islink(dst):\n",
    "        os.remove(dst)\n",
    "    if not os.path.exists(dst):\n",
    "        os.symlink(src, dst)\n",
    "    print(f\"[setup] {dst} -> {src}\")\n",
    "\n",
    "# 4) verify counts\n",
    "nt = len(os.listdir(f\"{d}/train2017\"))\n",
    "nv = len(os.listdir(f\"{d}/val2017\"))\n",
    "print(f\"[setup] train2017: {nt} files, val2017: {nv} files\")\n",
    "assert nt >= 100000, f\"train2017 too small: {nt}\"\n",
    "assert nv >= 4000, f\"val2017 too small: {nv}\"\n",
    "assert os.path.exists(f\"{d}/annotations/instances_train2017.json\")\n",
    "assert os.path.exists(f\"{d}/annotations/instances_val2017.json\")\n",
    "print(\"[setup] COCO OK — ready to train\")\n",
]

TRAIN_CELL = [
    "!cd /kaggle/working && python train.py --data-dir /kaggle/working/coco "
    "--ckpt-dir /kaggle/working/checkpoints-v2 "
    "--demo-dir /kaggle/working/demo-v2 --no-resume --skip-download\n",
]

SUMMARY_CELL = [
    "!ls -lh /kaggle/working/checkpoints-v2/ && echo '--- history ---' && "
    "cat /kaggle/working/checkpoints-v2/history.json && echo '--- demo ---' "
    "&& ls -lh /kaggle/working/demo-v2/\n",
]

nb = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# TS1 run 2 — table detection (Kaggle T4)\n",
                "From-scratch 5.23M-param detector (person / chair / dining "
                "table) on COCO 2017.\n",
                "Run 1 (Colab) diverged: loss NaN from epoch 3 (fp16 IoU "
                "overflow). This run uses the fixed script: fp32 loss, "
                "clamped reg, LR 1e-3, warmup 1000, grad clip 1.0, NaN guard "
                "(aborts after 10 non-finite steps).\n",
                "Fresh run: --no-resume, checkpoints-v2 / demo-v2. COCO comes "
                "from the Kaggle dataset awsaf49/coco-2017-dataset (mounted "
                "input, no download).\n",
            ],
            "execution_count": None,
            "outputs": [],
        },
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": SETUP_SHELL},
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": SETUP_PY},
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": TRAIN_CELL},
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
    "code_file": "train.ipynb",
    "dataset_sources": ["awsaf49/coco-2017-dataset"],
    "enable_gpu": True,
    "enable_internet": True,
    "id": "zainislamicstudio/ts1-run2-table-detect",
    "is_private": True,
    "kernel_type": "notebook",
    "language": "python",
    "title": "TS1 run2 table detect",
}

with open(os.path.join(OUT_DIR, "train.ipynb"), "w") as f:
    json.dump(nb, f)
with open(os.path.join(OUT_DIR, "kernel-metadata.json"), "w") as f:
    json.dump(metadata, f)
print(f"wrote {OUT_DIR}/train.ipynb + kernel-metadata.json")
