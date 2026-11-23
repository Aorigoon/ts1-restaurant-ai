#!/usr/bin/env python3
"""Build notebook/table_detect_train.ipynb from train.py.

The notebook contains the SAME code as train.py (split into cells by the
`# --- CELL: name ---` markers), plus Colab-only setup/run cells defined
here. Re-run this script after editing train.py to regenerate the notebook.
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN_PY = os.path.join(HERE, "train.py")
OUT = os.path.join(HERE, "notebook", "table_detect_train.ipynb")

MARKER = re.compile(r"^# --- CELL: (\w+) ---$")


def split_sections(path):
    """Split train.py into named sections. Text before the first marker
    is the 'imports' section (docstring + imports)."""
    sections = {"imports": []}
    current = "imports"
    with open(path) as f:
        for line in f:
            m = MARKER.match(line.rstrip("\n"))
            if m:
                current = m.group(1)
                sections[current] = []
                continue
            sections[current].append(line)
    # Strip leading/trailing blank lines per section.
    for name in sections:
        src = "".join(sections[name]).strip("\n")
        sections[name] = src + "\n"
    return sections


def code_cell(source):
    return {"cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": source.splitlines(keepends=True)}


def md_cell(source):
    return {"cell_type": "markdown",
            "metadata": {},
            "source": source.splitlines(keepends=True)}


# ---- Colab-only cells (not in train.py) ----

INTRO_MD = """# Restaurant Table Detector — Phase 1 Training

**Goal:** a from-scratch ~5.2M-param vision model (random init, **no pretrained
weights**) that detects **dining tables, people and chairs** in restaurant
frames. Trained on a filtered COCO 2017 subset (32k images, 25 epochs).

**Run top to bottom** (Runtime → Run all). Expected time on a Colab T4:
download ~10 min, training ~1.5–2.5 h, eval + demo ~5 min. Checkpoints go to
Google Drive, so a disconnect does **not** lose progress — just re-run and
training resumes from the latest checkpoint.

If any cell fails, re-run just that cell: downloads, index building and
training are all resumable.
"""

GPU_CHECK = """# 1) Check the GPU — training needs a T4/L4. If this shows no GPU:
#    Runtime -> Change runtime type -> T4 GPU, then re-run.
!nvidia-smi --query-gpu=name,memory.total --format=csv
import torch
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
"""

DRIVE_MOUNT = """# 2) Mount Google Drive (checkpoints + demo frames live here so they
# survive a runtime disconnect). A sign-in popup may appear — approve it.
from google.colab import drive
USE_DRIVE = True
try:
    drive.mount("/content/drive", force_remount=False)
    print("Drive mounted OK")
except Exception as e:
    print(f"Drive mount failed: {e}")
    print("Falling back to local checkpoints — they will be LOST if the")
    print("runtime disconnects. Re-run this cell to retry the mount.")
    USE_DRIVE = False
"""

PIP_INSTALL = """# 3) Dependencies. torch/torchvision/numpy/Pillow are preinstalled on Colab.
# pycocotools is optional (eval uses our own mAP code) — install failure is fine.
!pip install -q pycocotools tqdm || echo "pycocotools install failed (optional, continuing)"
import warnings
warnings.filterwarnings("ignore")
print("deps OK")
"""

CODE_INTRO_MD = """## Code

The cells below are the training code (same as `train.py`). Each cell defines
one part: config → data → dataset → model → FCOS loss → training. Run cells
come after the definitions.
"""

COLAB_PATHS = """# Colab paths: COCO on fast local disk, checkpoints + demo on Drive.
CFG["data_dir"] = "/content/coco"
if USE_DRIVE:
    CFG["ckpt_dir"] = "/content/drive/MyDrive/restaurant-ai/checkpoints"
    CFG["demo_dir"] = "/content/drive/MyDrive/restaurant-ai/demo"
else:
    CFG["ckpt_dir"] = "/content/restaurant-ai/checkpoints"
    CFG["demo_dir"] = "/content/restaurant-ai/demo"
print("data_dir :", CFG["data_dir"])
print("ckpt_dir :", CFG["ckpt_dir"])
print("demo_dir :", CFG["demo_dir"])
"""

RUN_DATA = """# 4) Download COCO 2017 (~19 GB) and build the filtered index.
# Skips anything already on disk; safe to re-run.
prepare_coco(CFG)
train_index = build_index(CFG, "train")
val_index = build_index(CFG, "val")
print(f"train images: {len(train_index)}, val images: {len(val_index)}")
"""

CHECK_LOADER = """# 5) Sanity-check the dataloader (one batch).
train_loader, val_loader = build_loaders(CFG, train_index, val_index)
images, targets = next(iter(train_loader))
print("batch images:", tuple(images.shape), images.dtype)
print("first image: boxes", tuple(targets[0]["boxes"].shape),
      "labels", targets[0]["labels"].tolist())
print("total boxes in batch:", sum(len(t["boxes"]) for t in targets))
"""

SMOKE_TEST = """# 6) Smoke test: one tiny forward + backward pass on random data.
# Catches shape bugs in seconds, before the hours-long training starts.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
test_model = TableDetector(CFG["num_classes"], CFG["fpn_width"]).to(device)
n = count_params(test_model)
print(f"parameters: {n:,} ({n / 1e6:.2f}M) — random init, no pretrained weights")
x = torch.randn(2, 3, CFG["img_size"], CFG["img_size"], device=device)
targets = [
    {"boxes": torch.tensor([[30., 40., 200., 250.], [10., 10., 60., 90.]],
                           device=device),
     "labels": torch.tensor([2, 0], device=device)},
    {"boxes": torch.tensor([[100., 120., 220., 300.]], device=device),
     "labels": torch.tensor([1], device=device)},
]
test_model.train()
cls_out, reg_out, ctr_out = test_model(x)
print("cls shapes:", [tuple(c.shape) for c in cls_out])
print("reg shapes:", [tuple(r.shape) for r in reg_out])
loss, l_cls, l_reg, l_ctr = fcos_loss(cls_out, reg_out, ctr_out,
                                      targets, test_model, CFG["img_size"])
loss.backward()
print(f"smoke test OK — loss {float(loss):.3f} (cls {float(l_cls):.3f} "
      f"reg {float(l_reg):.3f} ctr {float(l_ctr):.3f})")
del test_model, x, cls_out, reg_out, ctr_out
if torch.cuda.is_available():
    torch.cuda.empty_cache()
"""

RUN_TRAIN = """# 7) TRAIN. ~1.5–2.5 h on a T4. Keep this tab open (AI Pro has no
# background execution). If the runtime disconnects, just re-run from the
# top — training resumes from the latest checkpoint automatically.
train_index = build_index(CFG, "train")
val_index = build_index(CFG, "val")
train_loader, val_loader = build_loaders(CFG, train_index, val_index)
model, history = train(CFG, train_loader, val_loader)
"""

RUN_EVAL = """# 8) Evaluate the trained model on the 500-image val subset.
# If the runtime restarted after training, this reloads best.pt first.
try:
    model
    print("using in-memory trained model")
except NameError:
    print("no in-memory model (runtime restarted?) — loading best checkpoint")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TableDetector(CFG["num_classes"], CFG["fpn_width"]).to(device)
    ckpt_path = os.path.join(CFG["ckpt_dir"], "best.pt")
    if not os.path.exists(ckpt_path):
        ckpt_path = latest_checkpoint(CFG["ckpt_dir"])
    print(f"loading {ckpt_path}")
    model.load_state_dict(torch.load(ckpt_path, map_location=device)["model_state"])

device = next(model.parameters()).device
val_index = build_index(CFG, "val")
val_ds = CocoDetDataset(val_index, CFG["img_size"], augment=False)
val_loader = DataLoader(val_ds, batch_size=16, shuffle=False,
                        num_workers=CFG["num_workers"], pin_memory=True,
                        collate_fn=collate)
mean_ap, per_class = evaluate_map(model, val_loader, device, CFG)
print(f"FINAL val mAP@0.5: {mean_ap:.3f}")
"""

RUN_DEMO = """# 9) Save 6 annotated demo frames (with predicted boxes) to Drive.
device = next(model.parameters()).device
val_index = build_index(CFG, "val")
saved = save_demo_frames(model, val_index, device, CFG, n=6)
print("demo frames saved:")
for s in saved:
    print(" ", s)
"""

SUMMARY_MD = """## Done

- **Best weights:** `best.pt` in the Drive checkpoints folder
  (`MyDrive/restaurant-ai/checkpoints/`), plus `final.pt` and
  `checkpoint_ep*.pt` every 5 epochs, and `history.json` with the loss curve.
- **Demo frames:** 6 annotated images in `MyDrive/restaurant-ai/demo/`.
- **Next (Phase 2):** table occupancy + clean/dirty classification, then
  real restaurant footage for cleaning/behaviour — those need data that
  does not exist in public datasets.
"""


def main():
    sections = split_sections(TRAIN_PY)
    needed = ["imports", "config", "data", "dataset", "model", "fcos",
              "train"]
    for name in needed:
        assert name in sections, f"missing CELL section: {name}"
    assert "main" in sections, "missing CELL section: main"

    cells = [
        md_cell(INTRO_MD),
        code_cell(GPU_CHECK),
        code_cell(DRIVE_MOUNT),
        code_cell(PIP_INSTALL),
        md_cell(CODE_INTRO_MD),
        code_cell(sections["imports"]),
        code_cell(sections["config"]),
        code_cell(COLAB_PATHS),
        code_cell(sections["data"]),
        code_cell(RUN_DATA),
        code_cell(sections["dataset"]),
        code_cell(CHECK_LOADER),
        code_cell(sections["model"]),
        code_cell(sections["fcos"]),
        code_cell(SMOKE_TEST),
        code_cell(sections["train"]),
        code_cell(RUN_TRAIN),
        code_cell(RUN_EVAL),
        code_cell(RUN_DEMO),
        md_cell(SUMMARY_MD),
    ]
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3",
                           "language": "python",
                           "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(nb, f, indent=1)
    n_code = sum(1 for c in cells if c["cell_type"] == "code")
    print(f"wrote {OUT} ({len(cells)} cells, {n_code} code)")


if __name__ == "__main__":
    main()
