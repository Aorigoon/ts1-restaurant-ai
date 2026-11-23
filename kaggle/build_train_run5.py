#!/usr/bin/env python3
"""Build the TS1 RUN-5 training Kaggle notebook (T4 GPU) + metadata.

14 epochs, 512 input, batch 16, lr 5e-4, train-subset 48000 (the run-5
train.py includes ALL extras first, then fills with COCO — random
sampling would drop ~70% of the new distant-table data), val-subset 500.
Data: COCO 2017 (awsaf49/coco-2017-dataset) + merged run-5 annotations /
extras (zainislamicstudio/ts1-run5-data). train.py (49,131 B, run-5
version) from zainislamicstudio/ts1-train-py-xla.
NOTE (21 Nov): ts1-run5-data v3+ ships the merge as run5data.tar.part00..
(<=750MB parts; single-file uploads >1.5GB SSL-EOF, and -r zip failed on
the 4.84GB extra_images.zip). The setup cell extracts the parts before
reading the manifest — .part files are NOT auto-extracted by Kaggle.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "train-run5")
os.makedirs(OUT_DIR, exist_ok=True)

TRAIN_PY_BYTES = 49131

SETUP_SHELL = [
    "!nvidia-smi --query-gpu=name,memory.total --format=csv\n",
    "!python -c \"import torch; print('torch', torch.__version__, "
    "'cuda:', torch.cuda.is_available())\"\n",
    "!df -h /kaggle/working | tail -1\n",
    "!echo '=== input tree ==='; find /kaggle/input -maxdepth 3 -type d "
    "2>/dev/null | head -30\n",
]

SETUP_PY = [
    "import json, os, shutil, subprocess\n",
    "\n",
    "# 1) train.py from the ts1-train-py-xla dataset mount (run-5 version)\n",
    "cands = [\"/kaggle/input/ts1-train-py-xla/train.py\",\n",
    "         \"/kaggle/input/datasets/zainislamicstudio/ts1-train-py-xla/train.py\"]\n",
    "src = next((c for c in cands if os.path.exists(c)), None)\n",
    "assert src, \"train.py not found in the ts1-train-py-xla mount\"\n",
    "shutil.copy(src, \"/kaggle/working/train.py\")\n",
    "n = os.path.getsize(\"/kaggle/working/train.py\")\n",
    "print(f\"train.py: {n} bytes (from {src})\")\n",
    f"assert n == {TRAIN_PY_BYTES}, \"train.py size mismatch: %d != "
    f"{TRAIN_PY_BYTES} (stale dataset version?)\" % n\n",
    "\n",
    "# 2) discover COCO root (mount layout varies)\n",
    "cands = [\"/kaggle/input/coco-2017-dataset/coco2017\",\n",
    "         \"/kaggle/input/datasets/awsaf49/coco-2017-dataset/coco2017\"]\n",
    "root = next((c for c in cands if os.path.exists(\n",
    "    os.path.join(c, \"annotations\", \"instances_train2017.json\"))), None)\n",
    "assert root, \"COCO root not found under /kaggle/input\"\n",
    "print(f\"[setup] COCO root: {root}\")\n",
    "\n",
    "# 3) extract the merged run-5 data (tar parts) + read its manifest\n",
    "#    ts1-run5-data v3+ holds run5data.tar.part00.. — single-file\n",
    "#    uploads >1.5GB SSL-EOF, so the merge ships as <=750MB parts\n",
    "#    (.part files are NOT auto-extracted by Kaggle).\n",
    "import glob as _glob\n",
    "mount_cands = [\"/kaggle/input/ts1-run5-data\",\n",
    "               \"/kaggle/input/datasets/zainislamicstudio/ts1-run5-data\"]\n",
    "mount = next((c for c in mount_cands if os.path.isdir(c)), None)\n",
    "assert mount, \"ts1-run5-data mount not found\"\n",
    "merged = \"/kaggle/working/run5data\"\n",
    "if not os.path.exists(os.path.join(\n",
    "        merged, \"merged_annotations\", \"instances_train2017.json\")):\n",
    "    parts = sorted(_glob.glob(os.path.join(mount, \"run5data.tar.part*\")))\n",
    "    assert parts, \"no run5data.tar.part* in ts1-run5-data mount\"\n",
    "    print(f\"[setup] extracting {len(parts)} tar parts ...\")\n",
    "    os.makedirs(merged, exist_ok=True)\n",
    "    cat = subprocess.Popen([\"cat\"] + parts, stdout=subprocess.PIPE)\n",
    "    tar = subprocess.run([\"tar\", \"-xf\", \"-\", \"-C\", merged],\n",
    "                         stdin=cat.stdout, capture_output=True,\n",
    "                         text=True, timeout=1800)\n",
    "    cat.wait()\n",
    "    assert cat.returncode == 0 and tar.returncode == 0, \\\n",
    "        f\"extract failed: {tar.stderr[-300:]}\"\n",
    "    print(\"[setup] run5data extracted OK\")\n",
    "with open(os.path.join(merged, \"manifest.json\")) as f:\n",
    "    man = json.load(f)\n",
    "tot = man[\"merged_totals\"]\n",
    "print(f\"[setup] merged data: {merged}\")\n",
    "print(f\"[setup] merged totals: {tot}\")\n",
    "exp_extra = {\"train\": tot[\"train\"][\"images\"] - 118287,\n",
    "             \"val\": tot[\"val\"][\"images\"] - 5000}\n",
    "print(f\"[setup] expected extra images: {exp_extra}\")\n",
    "\n",
    "# 4) writable data dir: merged annotations (real copies) + COCO images\n",
    "#    (per-file symlinks) + extra images (real copies)\n",
    "d = \"/kaggle/working/coco\"\n",
    "os.makedirs(f\"{d}/annotations\", exist_ok=True)\n",
    "for f in (\"instances_train2017.json\", \"instances_val2017.json\"):\n",
    "    shutil.copy(os.path.join(merged, \"merged_annotations\", f),\n",
    "                os.path.join(d, \"annotations\", f))\n",
    "    print(f\"[setup] copied merged {f}\")\n",
    "for split in (\"train2017\", \"val2017\"):\n",
    "    dst = os.path.join(d, split)\n",
    "    os.makedirs(dst, exist_ok=True)\n",
    "    for f in os.listdir(os.path.join(root, split)):\n",
    "        os.symlink(os.path.join(root, split, f), os.path.join(dst, f))\n",
    "    shutil.copytree(os.path.join(merged, \"extra_images\", split), dst,\n",
    "                    dirs_exist_ok=True)\n",
    "    print(f\"[setup] {split} linked + extras copied\")\n",
    "\n",
    "# 5) verify counts (symlinks = COCO, real files = extras)\n",
    "def count_dir(path):\n",
    "    nl = nr = 0\n",
    "    for e in os.scandir(path):\n",
    "        if e.is_symlink():\n",
    "            nl += 1\n",
    "        else:\n",
    "            nr += 1\n",
    "    return nl, nr\n",
    "lt, rt = count_dir(f\"{d}/train2017\")\n",
    "lv, rv = count_dir(f\"{d}/val2017\")\n",
    "print(f\"[setup] train2017: {lt} COCO symlinks + {rt} extra files\")\n",
    "print(f\"[setup] val2017: {lv} COCO symlinks + {rv} extra files\")\n",
    "assert lt >= 118000 and rt == exp_extra[\"train\"], \"train2017 counts wrong\"\n",
    "assert lv >= 4900 and rv == exp_extra[\"val\"], \"val2017 counts wrong\"\n",
    "print(\"[setup] data OK — ready to train\")\n",
]

# subprocess with check=True (not a `!` shell line): a `!` command's nonzero
# exit does NOT fail the notebook, so a training crash would report COMPLETE.
TRAIN_CELL = [
    "import subprocess, sys\n",
    "subprocess.run([sys.executable, \"train.py\",\n",
    "    \"--data-dir\", \"/kaggle/working/coco\",\n",
    "    \"--ckpt-dir\", \"/kaggle/working/checkpoints-run5\",\n",
    "    \"--demo-dir\", \"/kaggle/working/demo-run5\",\n",
    "    \"--no-resume\", \"--skip-download\", \"--device\", \"cuda\",\n",
    "    \"--epochs\", \"14\", \"--img-size\", \"512\", \"--batch-size\", \"16\",\n",
    "    \"--lr\", \"5e-4\", \"--train-subset\", \"48000\", \"--val-subset\", \"500\"],\n",
    "    cwd=\"/kaggle/working\", check=True)\n",
]

SUMMARY_CELL = [
    "!ls -lh /kaggle/working/checkpoints-run5/ && echo '--- history ---' && "
    "cat /kaggle/working/checkpoints-run5/history.json && echo '--- demo ---' "
    "&& ls -lh /kaggle/working/demo-run5/\n",
]

nb = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# TS1 run-5 training (Kaggle T4, 14 epochs, 512)\n",
                "From-scratch 5.23M-param detector, run-5 data: COCO + "
                "run-3 extras + run-5 pool (28 datasets + OID + 2,613 "
                "teacher-labeled frames). Goal: distant-table recall 2% "
                "-> 20-30% on live footage. Recipe (run-4 fix): fp32 loss, "
                "warmup 2000, save_every 2, lr 5e-4, NaN guard. "
                "train-subset 48000 with extras-first sampling (run-5 "
                "train.py): all ~24k extras train, rest COCO.\n",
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
    "dataset_sources": ["awsaf49/coco-2017-dataset",
                        "zainislamicstudio/ts1-run5-data",
                        "zainislamicstudio/ts1-train-py-xla"],
    "enable_gpu": True,
    "enable_internet": True,
    "enable_tpu": False,
    "id": "zainislamicstudio/ts1-run5-gpu-14-epochs",
    "is_private": True,
    "kernel_type": "notebook",
    "language": "python",
    "title": "TS1 run5 GPU 14 epochs",
}

with open(os.path.join(OUT_DIR, "train.ipynb"), "w") as f:
    json.dump(nb, f)
with open(os.path.join(OUT_DIR, "kernel-metadata.json"), "w") as f:
    json.dump(metadata, f)
print(f"wrote {OUT_DIR}/train.ipynb + kernel-metadata.json")
