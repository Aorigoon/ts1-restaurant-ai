#!/usr/bin/env python3
"""Build the TS1 run-3 TPU SMOKE-TEST Kaggle notebook + kernel metadata.

Smoke test only (1 epoch, 3,200 train images): proves the XLA port of
train.py runs on a Kaggle TPU — loss finite + decreasing, no XLA crash,
checkpoints save. NOT the full run (that is 25 epochs on the full data).

Data: COCO 2017 from awsaf49/coco-2017-dataset (mounted input, as run 2)
+ merged run-3 annotations/extras from zainislamicstudio/ts1-run3-data.
train.py itself comes from zainislamicstudio/ts1-train-py-xla (private
dataset holding the XLA-ported script — no expiring download link).

The data dir is writable /kaggle/working/coco: annotations/ holds REAL
copies of the merged JSONs; train2017/val2017 hold per-file SYMLINKS to
the read-only COCO mount plus REAL copies of the extra images (symlinked
dirs can't take new files, and copying all of COCO would not fit the
~20 GB working disk).
Usage: build_tpu_notebook.py [smoke|full|gpu|run4]  (default smoke).
- smoke: 1-epoch TPU smoke test of the XLA port.
- full: 25-epoch TPU run (launched after Colab session 1 failed).
- gpu: 14-epoch Kaggle GPU run (primary route since Colab GPU quota
  ran out 11:20 PKT 17 Nov; ~1.7h GPU quota left, 14 epochs ~1.6h).
- run4: 14-epoch TPU run at 512 input (run 4: catch distant tables;
  same merged data). Batch 32: TPU v2-8 has 8 GB/core and the model
  is tiny (5.2M params), 4 imgs/core at 512 fits comfortably.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODE = sys.argv[1] if len(sys.argv) > 1 else "smoke"
assert MODE in ("smoke", "full", "gpu", "run4"), \
    "usage: build_tpu_notebook.py [smoke|full|gpu|run4]"
OUT_DIR = os.path.join(
    HERE, {"smoke": "tpu", "full": "tpu-full", "gpu": "gpu",
           "run4": "tpu-run4"}[MODE])
os.makedirs(OUT_DIR, exist_ok=True)

TRAIN_PY = os.path.join(HERE, "..", "train.py")
TRAIN_PY_BYTES = os.path.getsize(TRAIN_PY)

if MODE == "gpu":
    SETUP_SHELL = [
        "!nvidia-smi --query-gpu=name,memory.total --format=csv\n",
        "!python -c \"import torch; print('torch', torch.__version__, "
        "'cuda:', torch.cuda.is_available())\"\n",
    ]
else:
    SETUP_SHELL = [
        "!pip install torch_xla -q\n",
        "!python -c \"import torch; import torch_xla.core.xla_model as "
        "xm; print('torch', torch.__version__); "
        "print('xla device:', xm.xla_device())\"\n",
    ]

SETUP_PY = [
    "import json, os, shutil, subprocess\n",
    "\n",
    "# 1) train.py from the ts1-train-py-xla dataset mount\n",
    "cands = [\"/kaggle/input/ts1-train-py-xla/train.py\",\n",
    "         \"/kaggle/input/datasets/zainislamicstudio/ts1-train-py-xla/"
    "train.py\"]\n",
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
    "    os.path.join(c, \"annotations\", \"instances_train2017.json\"))), "
    "None)\n",
    "assert root, \"COCO root not found under /kaggle/input\"\n",
    "print(f\"[setup] COCO root: {root}\")\n",
    "\n",
    "# 3) discover the merged run-3 data mount\n",
    "cands = [\"/kaggle/input/ts1-run3-data\",\n",
    "         \"/kaggle/input/datasets/zainislamicstudio/ts1-run3-data\"]\n",
    "merged = next((c for c in cands if os.path.exists(\n",
    "    os.path.join(c, \"merged_annotations\", "
    "\"instances_train2017.json\"))), None)\n",
    "assert merged, \"ts1-run3-data mount not found\"\n",
    "print(f\"[setup] merged data: {merged}\")\n",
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
    "assert lt >= 118000 and rt == 3590, \"train2017 counts wrong\"\n",
    "assert lv >= 4900 and rv == 542, \"val2017 counts wrong\"\n",
    "print(\"[setup] data OK — ready to train\")\n",
]

CKPT = {"smoke": "checkpoints-tpu", "full": "checkpoints-tpu-full",
        "gpu": "checkpoints-gpu", "run4": "checkpoints-tpu-run4"}[MODE]
DEMO = {"smoke": "demo-tpu", "full": "demo-tpu-full",
        "gpu": "demo-gpu", "run4": "demo-tpu-run4"}[MODE]

if MODE == "smoke":
    TRAIN_CELL = [
        "!cd /kaggle/working && python train.py --data-dir "
        "/kaggle/working/coco "
        f"--ckpt-dir /kaggle/working/{CKPT} "
        f"--demo-dir /kaggle/working/{DEMO} --no-resume --skip-download "
        "--device xla --epochs 1 --train-subset 3200 --val-subset 128 "
        "--batch-size 32\n",
    ]
    MD = [
        "# TS1 run-3 TPU smoke test (Kaggle TPU, 1 epoch)\n",
        "Proves the XLA port of train.py runs on a TPU: loss finite "
        "and decreasing, no XLA crash, checkpoints save. "
        "SMOKE TEST ONLY — 1 epoch on 3,200 train images, not the "
        "full 25-epoch run.\n",
        "Data: COCO 2017 (awsaf49/coco-2017-dataset) + merged run-3 "
        "annotations/extras (zainislamicstudio/ts1-run3-data). "
        "train.py from zainislamicstudio/ts1-train-py-xla.\n",
    ]
    TITLE = "TS1 run3 TPU smoke test"
    KERNEL_ID = "zainislamicstudio/ts1-run3-tpu-smoke-test"
elif MODE == "full":
    TRAIN_CELL = [
        "!cd /kaggle/working && python train.py --data-dir "
        "/kaggle/working/coco "
        f"--ckpt-dir /kaggle/working/{CKPT} "
        f"--demo-dir /kaggle/working/{DEMO} --no-resume --skip-download "
        "--device xla --epochs 25 --batch-size 32\n",
    ]
    MD = [
        "# TS1 run-3 FULL training run (Kaggle TPU, 25 epochs)\n",
        "Full run-3 training on the merged dataset (COCO + TableMate + "
        "teacher labels, 121,877 train images). Launched after Colab "
        "session 1 failed (Drive phone verification expired). "
        "Defaults: 32,000 train subset, 500 val subset, batch 32, "
        "checkpoints every 5 epochs + best + final. Loss guard in "
        "train.py aborts after 10 non-finite steps.\n",
        "Data: COCO 2017 (awsaf49/coco-2017-dataset) + merged run-3 "
        "annotations/extras (zainislamicstudio/ts1-run3-data). "
        "train.py from zainislamicstudio/ts1-train-py-xla.\n",
    ]
    TITLE = "TS1 run3 TPU full run"
    KERNEL_ID = "zainislamicstudio/ts1-run3-tpu-full-run"
elif MODE == "gpu":
    TRAIN_CELL = [
        "# GPU run: 14 epochs (SAFE target). Kaggle GPU quota ~1.7h "
        "left; setup ~10 min + ~6.2 min/epoch -> ~1.6h. Run 2's best "
        "was also at epoch 14.\n",
        "!cd /kaggle/working && python train.py --data-dir "
        "/kaggle/working/coco "
        f"--ckpt-dir /kaggle/working/{CKPT} "
        f"--demo-dir /kaggle/working/{DEMO} --no-resume --skip-download "
        "--device cuda --epochs 14 --batch-size 32\n",
    ]
    MD = [
        "# TS1 run-3 GPU run (Kaggle GPU, 14 epochs)\n",
        "Primary route since Colab free T4 quota ran out 11:20 PKT "
        "17 Nov (2h idle wait overnight ate it). TPU smoke kernel "
        "still queued (12h+) — this GPU run is independent.\n",
        "14 epochs (NOT 25): quota ~1.7h left; 25 epochs would die "
        "mid-run and lose outputs. Run 2's best was at epoch 14. "
        "Defaults: 32,000 train subset, 500 val subset, batch 32, "
        "checkpoints every 5 epochs + best + final. Loss guard in "
        "train.py aborts after 10 non-finite steps.\n",
        "Data: COCO 2017 (awsaf49/coco-2017-dataset) + merged run-3 "
        "annotations/extras (zainislamicstudio/ts1-run3-data). "
        "train.py from zainislamicstudio/ts1-train-py-xla.\n",
    ]
    TITLE = "TS1 run3 GPU run 14 epochs"
    KERNEL_ID = "zainislamicstudio/ts1-run3-gpu-run-14-epochs"
else:
    TRAIN_CELL = [
        "# RUN 4: 512 input (distant tables), 14 epochs, same merged "
        "data. Batch 32 (TPU v2-8, 8 GB/core, tiny 5.2M-param model).\n",
        "!cd /kaggle/working && python train.py --data-dir "
        "/kaggle/working/coco "
        f"--ckpt-dir /kaggle/working/{CKPT} "
        f"--demo-dir /kaggle/working/{DEMO} --no-resume --skip-download "
        "--device xla --img-size 512 --epochs 14 --batch-size 32\n",
    ]
    MD = [
        "# TS1 RUN 4 (Kaggle TPU, 512 input, 14 epochs)\n",
        "Run 4: 512 input (320 -> 512) so distant tables are caught. "
        "Same merged run-3 data (train 121,877 / 890,524, val 5,542 / "
        "40,971; subsets 32,000 train / 500 val). Batch 32. "
        "Checkpoints every 5 epochs + best + final. Loss guard in "
        "train.py aborts after 10 non-finite steps.\n",
        "Data: COCO 2017 (awsaf49/coco-2017-dataset) + merged run-3 "
        "annotations/extras (zainislamicstudio/ts1-run3-data). "
        "train.py from zainislamicstudio/ts1-train-py-xla (v2+: "
        "--img-size flag).\n",
    ]
    TITLE = "TS1 run4 TPU 512"
    KERNEL_ID = "zainislamicstudio/ts1-run4-tpu-512"

SUMMARY_CELL = [
    f"!ls -lh /kaggle/working/{CKPT}/ && echo '--- history ---' && "
    f"cat /kaggle/working/{CKPT}/history.json && echo '--- demo ---' "
    f"&& ls -lh /kaggle/working/{DEMO}/\n",
]

nb = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": MD,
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
                        "zainislamicstudio/ts1-run3-data",
                        "zainislamicstudio/ts1-train-py-xla"],
    "enable_gpu": MODE == "gpu",
    "enable_internet": True,
    "enable_tpu": MODE != "gpu",
    "id": KERNEL_ID,
    "is_private": True,
    "kernel_type": "notebook",
    "language": "python",
    "title": TITLE,
}

with open(os.path.join(OUT_DIR, "train.ipynb"), "w") as f:
    json.dump(nb, f)
with open(os.path.join(OUT_DIR, "kernel-metadata.json"), "w") as f:
    json.dump(metadata, f)
print(f"wrote {OUT_DIR}/train.ipynb + kernel-metadata.json "
      f"(train.py bytes asserted: {TRAIN_PY_BYTES})")
