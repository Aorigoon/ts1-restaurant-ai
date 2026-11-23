# TS1 run-3 dataset assembly — MERGE STATUS (DONE 2026-11-16 ~22:20 PKT)

Real merge on Kaggle (CPU kernel, NO GPU quota used). Training is NOT part
of this task — it waits for the Saturday Kaggle reset or Zain's call on
Colab split-session.

## Kaggle assets (ALL PRIVATE — never publish)

| Asset | Slug | Size | Status |
|---|---|---|---|
| Extras dataset | `zainislamicstudio/ts1-run3-extras` | 461,594,736 B | ready |
| Merge kernel | `zainislamicstudio/ts1-run3-merge` (v2, CPU) | — | COMPLETE |
| **Merged run-3 dataset** | **`zainislamicstudio/ts1-run3-data`** | 629,532,017 B | **ready** |

- Kernel: https://www.kaggle.com/code/zainislamicstudio/ts1-run3-merge
- Run-3 data: https://www.kaggle.com/datasets/zainislamicstudio/ts1-run3-data
- Builder: `~/workspace/restaurant-ai/kaggle/build_merge_notebook.py`
  (kernel dir `~/workspace/restaurant-ai/kaggle/merge/`)

## Verified counts (in-kernel assert + independent local re-check)

COCO base (from the annotations zip, verified in-kernel):
- train: 118,287 images / 860,001 annotations
- val: 5,000 images / 36,781 annotations

Merged output:
- **train: 121,877 images (118,287 + 3,590), 890,524 anns (860,001 + 30,523)**
- **val: 5,542 images (5,000 + 542), 40,971 anns (36,781 + 4,190)**
- Extra anns total (manifest): **34,713** = 29,649 TableMate + 5,064 teacher
  (train 30,523 + val 4,190) — exact match with the local dry run.
- Extra anns ON extra images: exactly 30,523 / 4,190; categories only 1/62/67.
- Extra image file names in the merged JSONs match the local extra_images
  layout exactly (3,590 train + 542 val).
- 0 duplicate annotation IDs, 0 duplicate image IDs in both merged files.
- Valid COCO structure (images / annotations / categories keys present).

`ts1-run3-data` contents: `merged_annotations/instances_{train,val}2017.json`
(509 MB + 23 MB), `extra_images/{train2017,val2017}/` (3,590 + 542 JPGs),
`manifest.json`, `base_counts.json`.

Local copies: `merge-output/` (merged JSONs + manifest + base_counts +
kernel log), `kaggle-run3-data/` (dataset upload dir),
`kaggle-extras/` (extras upload dir), `dryrun-teacher/` (dry run).

## What the run-3 training kernel must do with ts1-run3-data

train.py is COCO-hardcoded: it reads
`{data_dir}/annotations/instances_{split}2017.json` and images as
`{data_dir}/{split}2017/{file_name}`. The training kernel must:
1. Attach `ts1-run3-data` (merged annotations + extra images).
2. Let train.py download COCO images itself (train2017.zip/val2017.zip),
   then copy `merged_annotations/*.json` over
   `{data_dir}/annotations/` and `extra_images/{split}2017/*` into
   `{data_dir}/{split}2017/`.
   (train.py's own download_file already has the insecure fallback for
   images.cocodataset.org — see lesson 1 below.)

## Lessons / gotchas (for next time)

1. **Kaggle's egress proxy breaks TLS for images.cocodataset.org**
   (hostname mismatch) — curl, wget AND urllib all fail verification.
   Kernel v1 died on this. Fix (same as train.py's last resort):
   `curl -k` / `wget --no-check-certificate`, integrity proven by the
   zip CRC check + the base-count assertions (118,287 / 5,000).
2. **`kaggle datasets create` skips folders without `--dir-mode zip`.**
3. **Dataset titles must be 6–50 chars** — the first title (57 chars)
   was rejected; shortened to "TS1 run 3 data (merged COCO + extras)".
4. **Kernel outputs download one file at a time** — 4,132 extra images
   would have taken ~80 min. Use `--file-pattern` (matches the BASENAME,
   not the path: `instances_.*2017\.json` worked, `merged_annotations`
   did not). Extra images were rebuilt locally instead (same script +
   inputs = identical split layout; manifest byte-identical to dry run).
5. **COCO base annotation IDs reach the 900-billion range**
   (900,100,000,149–909,000,554,145; 10,052 in train, 446 in val).
   "id >= 50M" does NOT identify extra annotations — use
   image_id >= 10M (extras) instead. No ID collisions: extras use
   50,000,000–50,034,712, far from the 900B+ base IDs. train.py never
   reads annotation `id` anyway (groups by image_id only).
6. **Markdown cells must not carry `execution_count`/`outputs`** in
   nbformat 4 (nbconvert validation noise; fixed in the builder).
7. **New datasets take a few minutes to appear**: right after upload,
   `datasets list` did not show it and `datasets status` 403'd; both
   were fine ~2 min later ("ready"). Wait, don't re-create.
8. Kernel v1→v2: same slug `ts1-run3-merge` (title-derived); push with
   the same id reuses the kernel, no 409.

## Train/test separation

The original test clips (`footage-test/live-restaurant/clips/`) were NOT
used anywhere in this merge — training data is fresh dinner-rush frames
only (teacher labels) + TableMate + COCO.
