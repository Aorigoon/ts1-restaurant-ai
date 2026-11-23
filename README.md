# Restaurant Camera AI — Phase 1: Table Detector

From-scratch small vision model that detects **dining tables, people and
chairs** in restaurant frames. No pretrained weights anywhere — random init,
our own architecture, trained on our own filtered COCO subset. Built for the
8 AM demo on 15 Nov 2026.

## Files

| File | What it is |
|---|---|
| `notebook/table_detect_train.ipynb` | **Run this on Colab.** Same code as `train.py`, split into cells with setup + run steps. |
| `train.py` | Same training code as a standalone script (Colab shell or any GPU machine). |
| `build_notebook.py` | Regenerates the notebook from `train.py` (edit `train.py`, re-run this). |
| `param_count.py` | Analytic param count (no torch needed). |
| `validate.py` | Syntax-checks the notebook + `train.py` without torch. |
| `test_logic.py` | Unit-tests the numpy-only eval helpers + architecture consistency. |

## Model (5.23M params, verified)

- **Backbone — 3.36M params.** Depthwise-separable conv blocks
  (MobileNet-STYLE, but our own code — no torchvision weights). Stem 3→32,
  then 5 stages: 64 / 128 / 256 / 512 / 1024 channels. Input 320×320.
- **FPN — 0.67M params.** Top-down fusion of the last 3 stages to 128
  channels at strides 8 / 16 / 32 (40×40, 20×20, 10×10).
- **Detection head — 1.19M params.** Shared anchor-free (FCOS-style) head:
  class logits + centerness + l/t/r/b box distances, 4-conv towers with
  GroupNorm, one learnable regression scale per level.
- **Losses:** sigmoid focal loss (class) + IoU loss (boxes) + BCE
  (centerness). **Optimiser:** AdamW, lr 2e-3, 300-step warmup, cosine
  decay. **AMP** mixed precision, batch 32.

Total: **5,227,211 params** — run `python3 param_count.py` to verify.
The notebook also prints the true torch count in the smoke-test cell.

## How to run (Colab — the planned route)

1. Open `notebook/table_detect_train.ipynb` in Colab (upload it, or open
   from Drive).
2. Runtime → Change runtime type → **T4 GPU**.
3. Runtime → **Run all**. Approve the Drive sign-in popup when it appears.
4. **Keep the tab open** — Google AI Pro has no background execution, so
   closing the tab stops training.

## How to run (script)

```bash
python train.py --data-dir /content/coco \
    --ckpt-dir /content/drive/MyDrive/restaurant-ai/checkpoints \
    --demo-dir /content/drive/MyDrive/restaurant-ai/demo
```

Useful flags: `--epochs 25`, `--batch-size 32`, `--no-resume` (fresh start),
`--eval-only` (load `best.pt`, run eval + demo, no training),
`--skip-download` (COCO already present), `--allow-cpu` (not recommended).

## Expected time & cost (Colab T4)

| Step | Time |
|---|---|
| COCO download (~19 GB) + unzip | ~10–15 min |
| Index build (cached afterwards) | ~2 min |
| Training: 32k images × 25 epochs, batch 32 | ~1.5–2.5 h |
| Eval (500 val images) + 6 demo frames | ~5 min |
| **Total** | **~2–3 h** |

Compute units: ~3–4 GPU-hours × ~1.2 units/h (T4) ≈ **4–6 units** —
well under the 200/month allowance and the ~20-unit budget. Even on an L4
(~1.7 units/h) it stays under ~7 units. No purchases are made by the code.

## Resume behaviour (disconnect-safe)

- Checkpoints go to **Google Drive**
  (`MyDrive/restaurant-ai/checkpoints/`): every 5 epochs
  (`checkpoint_ep{N}.pt`) + `best.pt` (best val mAP) + `final.pt`, plus
  `history.json` with the per-epoch loss.
- Downloads, unzip and index building all skip work already done.
- If the runtime disconnects, re-run the notebook from the top: it
  re-mounts Drive, skips the download, and **resumes training from the
  latest checkpoint** automatically.
- If Drive mounting fails, checkpoints fall back to local
  `/content/restaurant-ai/checkpoints/` (with a loud warning — those are
  lost on disconnect, so fix the mount and re-run).

## Outputs

- `MyDrive/restaurant-ai/checkpoints/best.pt` — best weights (load with
  `torch.load(...)["model_state"]` into a `TableDetector`).
- `MyDrive/restaurant-ai/checkpoints/history.json` — loss + mAP per epoch.
- `MyDrive/restaurant-ai/demo/demo_1.jpg` … `demo_6.jpg` — annotated
  frames (red = person, green = chair, blue = dining table).

## Data

COCO 2017, filtered to images containing at least one of our classes
(COCO ids: person = 1, chair = 62, dining table = 67), 32,000 train /
500 val images, sampled with a fixed seed. The filtered index is cached
as `index_train.json` / `index_val.json` in the data dir.

To add classes (e.g. cup = 47, bottle = 44, bowl = 51): add the COCO id
to `COCO_CAT_TO_CLASS` and the name to `CLASSES` in `train.py`, delete the
cached `index_*.json`, re-run. (Small objects like cups are hard at
320 px — expect lower AP on them.)

## Troubleshooting

- **"No GPU found!"** — Colab gave a CPU runtime. Runtime → Change
  runtime type → T4 GPU, then re-run.
- **Download fails** — the downloader retries once; re-running the cell
  resumes (completed files are kept, partial files are deleted).
- **Out of disk** — COCO needs ~36 GB during setup (zip + extracted);
  the zips are deleted after extraction. Check free space in the data
  cell's printout.
- **Loss is NaN / stays high** — from-scratch detectors are sensitive
  early on; the warmup + grad clipping + focal bias init are there for
  this. If it still diverges, re-run with `--lr 1e-3`.

## What was NOT verified (no GPU / no torch on this VM)

- The code was **syntax-checked and logic-tested only** (see
  `validate.py` / `test_logic.py`). It has **not** been executed
  end-to-end — the first real run is the Colab smoke-test cell, which
  runs one tiny forward + backward pass before training starts.
- Real training speed and final mAP are estimates until the Colab run.
  A from-scratch detector on 32k images / 25 epochs should reach a
  usable demo-level mAP@0.5, but the exact number is unknown until it
  trains.
