#!/usr/bin/env python3
"""Build the TS1 RUN-6 TPU TRAINING PROBE Kaggle notebook + metadata.

Small viability probe BEFORE any full-train decision (Zain's TPU direction,
22 Nov 12:45). Known history: the run-3 TPU smoke test FAILED — XLA loss
non-finite from step 1 + ~34 s/step — so TPU training is NOT proven viable.
This probe checks exactly that, cheaply:
  (a) loss finite on XLA over 40 steps (1 epoch, train-subset 640, batch 16)
  (b) s/step -> min/epoch projection for a full 10-epoch run.

train6.py (55,694 B, P2 level) from zainislamicstudio/ts1-train6-py.
Data: run-5 merged data (ts1-run5-data) + COCO — the probe measures
viability/speed, not quality, so run-6 labels are not needed.
Verdict rules (in the notebook's last cell):
  - kernel ERROR with the NaN abort  -> TPU training NOT VIABLE (run-3 repeat)
  - s/step <= 1.8s (10 ep <= ~15h TPU) -> VIABLE, train on TPU
  - s/step > 1.8s                     -> NOT VIABLE at 10 ep, hold for GPU refresh
  NOTE: probe s/step INCLUDES XLA compile amortised over 40 steps, so it is
  a pessimistic (conservative) estimate — the real train will be faster.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "probe-tpu-train6")
os.makedirs(OUT_DIR, exist_ok=True)

SRC = os.path.join(HERE, "train-run5", "train.ipynb")
with open(SRC) as f:
    nb = json.load(f)

cells = nb["cells"]
assert len(cells) == 5, f"unexpected run-5 notebook shape: {len(cells)} cells"

# --- cell 0: markdown header -> probe description ---
# (run-5's markdown cell carries execution_count/outputs, which strict
# nbformat validation rejects — strip them; Kaggle accepts either shape.)
cells[0].pop("execution_count", None)
cells[0].pop("outputs", None)
cells[0]["source"] = [
    "# TS1 run-6 TPU TRAINING PROBE (1 epoch, 640 images, train6.py + P2)\n",
    "Viability probe BEFORE any full-train decision. Run-3 TPU smoke FAILED "
    "(XLA loss non-finite from step 1, ~34 s/step) — this probe re-tests "
    "with the run-6 model (P2 level, 5.39M params): (a) is the loss finite "
    "on XLA over 40 steps? (b) s/step -> min/epoch for a 10-epoch run? "
    "Data is run-5 merged (probe measures viability/speed, not quality). "
    "Verdict in the last cell.\n",
]

# --- cell 1: setup shell -> TPU checks (no nvidia-smi on TPU) ---
cells[1]["source"] = [
    "!python -c \"import torch; print('torch', torch.__version__)\"\n",
    "!python -c \"import torch_xla.core.xla_model as xm; "
    "print('xla device:', xm.xla_device())\"\n",
    "!df -h /kaggle/working | tail -1\n",
    "!echo '=== input tree ==='; find /kaggle/input -maxdepth 3 -type d "
    "2>/dev/null | head -30\n",
]

# --- cell 2: setup py -> train6.py from ts1-train6-py (rest unchanged) ---
src2 = "".join(cells[2]["source"])
src2 = src2.replace("ts1-train-py-xla/train.py",
                    "ts1-train6-py/train6.py")
src2 = src2.replace("zainislamicstudio/ts1-train-py-xla/train.py",
                    "zainislamicstudio/ts1-train6-py/train6.py")
src2 = src2.replace("train.py not found in the ts1-train-py-xla mount",
                    "train6.py not found in the ts1-train6-py mount")
src2 = src2.replace('shutil.copy(src, "/kaggle/working/train.py")',
                    'shutil.copy(src, "/kaggle/working/train6.py")')
src2 = src2.replace('os.path.getsize("/kaggle/working/train.py")',
                    'os.path.getsize("/kaggle/working/train6.py")')
src2 = src2.replace('print(f"train.py: {n} bytes (from {src})")',
                    'print(f"train6.py: {n} bytes (from {src})")')
src2 = src2.replace("assert n == 49131, \"train.py size mismatch: %d != "
                    "49131 (stale dataset version?)\" % n",
                    "assert n == 55694, \"train6.py size mismatch: %d != "
                    "55694 (stale dataset version?)\" % n")
src2 = src2.replace("# 1) train.py from the ts1-train-py-xla dataset mount "
                    "(run-5 version)",
                    "# 1) train6.py from the ts1-train6-py dataset mount "
                    "(run-6 version, P2 level)")
assert "train6.py" in src2 and "49131" not in src2, "setup cell edit failed"
assert "ts1-train-py-xla" not in src2, "stale dataset ref in setup cell"
cells[2]["source"] = [src2]

# --- cell 3: train -> train6.py, xla, 1 epoch, subset 640/100 ---
cells[3]["source"] = [
    "import subprocess, sys\n",
    "subprocess.run([sys.executable, \"train6.py\",\n",
    "    \"--data-dir\", \"/kaggle/working/coco\",\n",
    "    \"--ckpt-dir\", \"/kaggle/working/checkpoints-probe\",\n",
    "    \"--demo-dir\", \"/kaggle/working/demo-probe\",\n",
    "    \"--no-resume\", \"--skip-download\", \"--device\", \"xla\",\n",
    "    \"--epochs\", \"1\", \"--img-size\", \"512\", \"--batch-size\", \"16\",\n",
    "    \"--lr\", \"5e-4\", \"--train-subset\", \"640\", \"--val-subset\", \"100\"],\n",
    "    cwd=\"/kaggle/working\", check=True)\n",
]

# --- cell 4: summary -> verdict (loss finite? s/step? 10-ep projection) ---
cells[4]["source"] = [
    "import json, math, os\n",
    "h = json.load(open('/kaggle/working/checkpoints-probe/history.json'))\n",
    "rec = h[0]\n",
    "loss = rec['loss']\n",
    "minutes = rec['minutes']\n",
    "steps = 640 // 16  # train-subset 640, batch 16\n",
    "sps = minutes * 60 / steps\n",
    "full_steps_per_epoch = 48000 // 16  # full run-6 train subset\n",
    "min_per_epoch = sps * full_steps_per_epoch / 60\n",
    "ten_ep_hours = min_per_epoch * 10 / 60\n",
    "print(f'PROBE: loss={loss:.3f} finite={math.isfinite(loss)}')\n",
    "print(f'PROBE: epoch minutes={minutes:.2f} over {steps} steps')\n",
    "print(f'PROBE: s/step={sps:.2f} (INCLUDES XLA compile over 40 steps)')\n",
    "print(f'PROBE: projected min/epoch (48k subset)={min_per_epoch:.1f}')\n",
    "print(f'PROBE: projected 10-epoch hours={ten_ep_hours:.1f} "
    "(TPU budget 19.32h)')\n",
    "print('PROBE VERDICT:', 'VIABLE — train on TPU' if math.isfinite(loss) "
    "and sps <= 1.8 else 'NOT VIABLE — hold for GPU refresh (28 Nov)')\n",
    "!ls -lh /kaggle/working/checkpoints-probe/\n",
]

metadata = {
    "code_file": "train.ipynb",
    "dataset_sources": ["awsaf49/coco-2017-dataset",
                        "zainislamicstudio/ts1-run5-data",
                        "zainislamicstudio/ts1-train6-py"],
    "enable_gpu": False,
    "enable_internet": True,
    "enable_tpu": True,
    "id": "zainislamicstudio/ts1-run6-tpu-training-probe",
    "is_private": True,
    "kernel_type": "notebook",
    "language": "python",
    "title": "TS1 run6 TPU training probe",
}

with open(os.path.join(OUT_DIR, "train.ipynb"), "w") as f:
    json.dump(nb, f)
with open(os.path.join(OUT_DIR, "kernel-metadata.json"), "w") as f:
    json.dump(metadata, f)
print(f"wrote {OUT_DIR}/train.ipynb + kernel-metadata.json")
