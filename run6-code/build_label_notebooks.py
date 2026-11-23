#!/usr/bin/env python3
"""Build the run-6 labeling kernels from the run6-code/ scripts.

Generates:
  kaggle/label-run6-smoke/smoke.ipynb + kernel-metadata.json
    (TPU smoke: Grounding DINO on XLA, table pass, 5 Marunuma frames)
  kaggle/label-run6/label.ipynb + kernel-metadata.json
    (full sliced labeling; --accelerator tpu|gpu picks the device flag
    and the metadata enable_* flags — regenerate to switch after the
    smoke verdict)

The .py files stay the source of truth; the notebooks embed them via
%%writefile cells (same pattern as run 5's label.ipynb).
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CODE = HERE


def code_cell(source):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": source.splitlines(keepends=True)}


def md_cell(source):
    return {"cell_type": "markdown", "metadata": {},
            "source": source.splitlines(keepends=True)}


def nb(cells):
    return {"cells": cells,
            "metadata": {"kernelspec": {"display_name": "Python 3",
                                        "language": "python",
                                        "name": "python3"},
                         "language_info": {"name": "python",
                                           "version": "3.10.0"}},
            "nbformat": 4, "nbformat_minor": 4}


def write_nb(path, cells):
    with open(path, "w") as f:
        json.dump(nb(cells), f, indent=1)
    print(f"wrote {path} ({len(cells)} cells)")


def write_meta(path, meta):
    with open(path, "w") as f:
        json.dump(meta, f, indent=1)
    print(f"wrote {path}")


ENV_CELL = """# Environment: check accelerator WITHOUT initializing XLA here.
# The TPU can be opened by ONE process only: the notebook kernel must NOT
# call xm.xla_device() (it would hold /dev/vfio/0 and the worker
# subprocess would fail with "Device or resource busy" — this killed
# smoke v1 at 01:11 PKT 23 Nov). The worker subprocess is the sole XLA
# user; this cell only verifies the import.
import torch
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available())
try:
    import torch_xla.core.xla_model as xm
    print("torch_xla import OK (client NOT initialized in this process)")
except Exception as e:
    print("no torch_xla:", type(e).__name__, e)
!pip install -q "transformers>=4.48" timm
!python -c "import transformers; print('transformers', transformers.__version__)"
!echo '=== input tree ==='; find /kaggle/input -maxdepth 3 2>/dev/null | head -20; df -h /kaggle/working | tail -1
"""

# Same extraction cell as run 5 (proven): cat .part* tars, find manifest.
EXTRACT_CELL = """import glob, json, os, subprocess

# 1) extract the split tar parts (cat in sorted order, tar -xf)
cands = [
    "/kaggle/input/ts1-run5-raw-frames",
    "/kaggle/input/datasets/zainislamicstudio/ts1-run5-raw-frames",
]
inp = next((c for c in cands if os.path.isdir(c)), None)
assert inp, "ts1-run5-raw-frames mount not found"
parts = sorted(glob.glob(os.path.join(inp, "*.part*")))
assert parts, f"no .part files under {inp}: " + str(os.listdir(inp))
print(f"[setup] parts: {len(parts)} files, "
      f"{sum(os.path.getsize(p) for p in parts)/1e6:.0f} MB")
os.makedirs("/kaggle/working/frames_data", exist_ok=True)
cat = subprocess.Popen(["cat"] + parts, stdout=subprocess.PIPE)
tar = subprocess.run(["tar", "-xf", "-", "-C",
                      "/kaggle/working/frames_data"],
                     stdin=cat.stdout, capture_output=True, text=True,
                     timeout=1800)
cat.wait()
assert cat.returncode == 0 and tar.returncode == 0, (
    f"extract failed: cat={cat.returncode} tar={tar.returncode} "
    f"{tar.stderr[-500:]}")
print("[setup] extracted OK")

# 2) find frames_manifest.json (flat layout: jpgs + manifest together)
r = subprocess.run(["find", "/kaggle/working/frames_data", "-name",
                    "frames_manifest.json"], capture_output=True,
                   text=True, timeout=120)
hits = [h.strip() for h in r.stdout.splitlines() if h.strip()]
assert len(hits) == 1, f"frames_manifest.json hits: {hits}"
root = os.path.dirname(hits[0])
man_path = hits[0]
# frames live beside the manifest OR in a frames/ subdir (tar layout)
jpgs = [f for f in os.listdir(root) if f.endswith(".jpg")]
frames_dir = root
if not jpgs and os.path.isdir(os.path.join(root, "frames")):
    frames_dir = os.path.join(root, "frames")
    jpgs = [f for f in os.listdir(frames_dir) if f.endswith(".jpg")]
print(f"[setup] frames dir: {frames_dir} ({len(jpgs)} jpgs)")
assert len(jpgs) == 2613, f"frames {len(jpgs)} != 2613"
with open(man_path) as f:
    man = json.load(f)
assert len(man) == 2613, f"manifest {len(man)} != 2613"
streams = sorted({v.get('stream', '?') for v in man.values()})
print(f"[setup] manifest OK: {len(man)} entries, streams={streams}")
os.environ["FRAMES_DIR"] = frames_dir
os.environ["MANIFEST"] = man_path
print("[setup] frames OK — ready to label")
"""


def build_smoke():
    with open(os.path.join(CODE, "smoke_tpu.py")) as f:
        smoke_src = f.read()
    cells = [
        md_cell("# TS1 run-6 TPU smoke test — Grounding DINO-tiny on XLA\n"
                "Does IDEA-Research/grounding-dino-tiny (deformable attention) "
                "run on Kaggle TPU? Table pass only, 5 Marunuma frames: "
                "warmup (XLA compile) + full-frame + 2x2@60% tiles + 3x3@50% "
                "tiles (run-6 table grid) + a higher-res probe. Prints "
                "per-frame box counts + latencies and a VIABLE / NOT VIABLE "
                "verdict. If VIABLE, the full run-6 labeling runs on TPU "
                "(19.32h available) and saves the scarce GPU hours for "
                "training."),
        code_cell(ENV_CELL),
        code_cell(EXTRACT_CELL),
        code_cell("%%writefile /kaggle/working/smoke_tpu.py\n" + smoke_src),
        code_cell("""import subprocess, sys, os
subprocess.run([sys.executable, "/kaggle/working/smoke_tpu.py",
    "--frames-dir", os.environ["FRAMES_DIR"],
    "--manifest", os.environ["MANIFEST"],
    "--out", "/kaggle/working/smoke_summary.json",
    "--stream", "marunuma", "--n-frames", "5"],
    cwd="/kaggle/working", check=True)
"""),
        code_cell("!cat /kaggle/working/smoke_summary.json"),
    ]
    d = os.path.join(ROOT, "kaggle", "label-run6-smoke")
    os.makedirs(d, exist_ok=True)
    write_nb(os.path.join(d, "smoke.ipynb"), cells)
    write_meta(os.path.join(d, "kernel-metadata.json"), {
        "code_file": "smoke.ipynb",
        "dataset_sources": ["zainislamicstudio/ts1-run5-raw-frames"],
        "enable_gpu": False,
        "enable_tpu": True,
        "enable_internet": True,
        "id": "zainislamicstudio/ts1-run6-tpu-smoke-grounding-dino-on-xla",
        "is_private": True,
        "kernel_type": "notebook",
        "language": "python",
        "title": "TS1 run6 TPU smoke (Grounding DINO on XLA)",
    })


def build_full(accelerator):
    assert accelerator in ("tpu", "gpu")
    device = "xla" if accelerator == "tpu" else "cuda"
    with open(os.path.join(CODE, "label_frames_run6.py")) as f:
        label_src = f.read()
    with open(os.path.join(CODE, "clean_labels_run6.py")) as f:
        clean_src = f.read()
    cells = [
        md_cell(f"# TS1 run-6 teacher labeling — Grounding DINO-tiny, sliced "
                f"({accelerator.upper()})\n"
                "Auto-labels the 2,613 run-5 raw frames with SLICED inference "
                "on ALL streams, ALL THREE classes: table pass 3x3 @ 50% "
                "crops (2x scale gain), chair/person passes 2x2 @ 60%. "
                "Run 5 sliced only tables on 5 streams at 2x2@60% and live "
                "distant-table recall stayed ~5%. Threshold 0.15, 3 separate "
                "class passes, dedupe IoU 0.5, checkpoint every 100 frames. "
                "Output: labels_raw.json + labels_clean.json (score>=0.30, "
                "no table zones >25%, per-class NMS 0.5) + labels_stats.json "
                "(incl. tile-only counts = boxes slicing ADDED). "
                "FP filter + eye-check run locally after download. "
                "No training here."),
        code_cell(ENV_CELL),
        code_cell(EXTRACT_CELL),
        code_cell("%%writefile /kaggle/working/label_frames_run6.py\n"
                  + label_src),
        code_cell("%%writefile /kaggle/working/clean_labels_run6.py\n"
                  + clean_src),
        code_cell(f"""import subprocess, sys, os
subprocess.run([sys.executable, "/kaggle/working/label_frames_run6.py",
    "--frames-dir", os.environ["FRAMES_DIR"],
    "--manifest", os.environ["MANIFEST"],
    "--out", "/kaggle/working/labels_raw.json",
    "--stats-out", "/kaggle/working/labels_stats.json",
    "--device", "{device}",
    "--table-grid", "3", "--table-frac", "0.5",
    "--other-grid", "2", "--other-frac", "0.6",
    "--slice-classes", "table,chair,person",
    "--slice-cutoff-min", "650"],
    cwd="/kaggle/working", check=True)
"""),
        code_cell("""import subprocess, sys
subprocess.run([sys.executable, "/kaggle/working/clean_labels_run6.py",
    "--in", "/kaggle/working/labels_raw.json",
    "--out", "/kaggle/working/labels_clean.json"],
    cwd="/kaggle/working", check=True)
"""),
        code_cell("!ls -lh /kaggle/working/*.json && echo '--- stats ---' && cat /kaggle/working/labels_stats.json"),
    ]
    d = os.path.join(ROOT, "kaggle", "label-run6")
    os.makedirs(d, exist_ok=True)
    write_nb(os.path.join(d, "label.ipynb"), cells)
    write_meta(os.path.join(d, "kernel-metadata.json"), {
        "code_file": "label.ipynb",
        "dataset_sources": ["zainislamicstudio/ts1-run5-raw-frames"],
        "enable_gpu": accelerator == "gpu",
        "enable_tpu": accelerator == "tpu",
        "enable_internet": True,
        "id": "zainislamicstudio/ts1-run6-teacher-labels-sliced",
        "is_private": True,
        "kernel_type": "notebook",
        "language": "python",
        "title": "TS1 run6 teacher labels sliced",
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--accelerator", default="tpu", choices=["tpu", "gpu"],
                    help="accelerator for the FULL kernel (smoke is always TPU)")
    args = ap.parse_args()
    build_smoke()
    build_full(args.accelerator)
    print("done — smoke (TPU) + full (%s) kernels built" % args.accelerator)


if __name__ == "__main__":
    main()
