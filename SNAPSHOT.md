# TS1 — Snapshot Map (23 Nov 2026)

Table Service 1: from-scratch restaurant-camera AI (person / chair / dining-table
detection + FREE/BOOKED/CLOSED occupancy). Model: 5,227,211 params, own
depthwise-separable backbone + FPN + FCOS-style head. Run 6 STOPPED 23 Nov 2026
(Zain's order). This repo holds **code + docs only**. Data lives on Kaggle,
checkpoints + footage on Drive. VM copy (`~/workspace/restaurant-ai/`, 17 GB)
is deleted after this snapshot is confirmed — see the coverage map below.

## Code (this repo)
- `train.py` (49,131 B, run 5 recipe) + `train6.py` (55,694 B, run 6 P2 level)
- `run5-code/`, `run6-code/`, `kaggle/` (notebook builders + notebooks),
  `notebook/`, `footage-test/` scripts + reports, `run5/` + `run6/` status +
  monitor scripts + logs, `run5-data/` + `run3-data/` docs + manifests.
- No secrets in this repo: no kaggle.json, no .env, no tokens, no credentials.
  (Verified by grep, 23 Nov 2026.)

## Data — Kaggle (PRIVATE, user `zainislamicstudio`, all verified 23 Nov 2026)
| Dataset | Content | Verified |
|---|---|---|
| `ts1-run5-data` | Merged run-5 training data, 8 tar parts, 5,821,696,000 B | 8 parts, exact sizes |
| `ts1-run5-labeled` | Labeled pool: 29 datasets, 22,046 imgs, 207,921 boxes (manifest.json) | manifest counts match |
| `ts1-run5-raw-frames` | Raw stream frames, 2,613 jpgs, frames.tar.part00 498,974,720 B | part present |
| `ts1-run5-teacher-labels` | Filtered teacher labels: labels_clean.json 4,943,552 B + stats + README | byte-exact |
| `ts1-run5-labels-raw` | Raw teacher labels: labels_raw.json 23,598,921 B + unfiltered labels_clean.json 5,054,921 B + eye sheets | NEW, 23 Nov snapshot |
| `ts1-train-py-xla` | train.py 49,131 B | byte-exact |
| `ts1-train6-py` | train6.py 55,694 B | byte-exact |
| `ts1-run3-data` | Merged run-3 data: 4,136 files, 1,019,655,139 B | file-by-file vs local, 0 mismatch |
| `ts1-run3-extras` | TableMate images + dinner frames: 4,136 files, 467,977,443 B | basename+size, 0 mismatch |
| `ts1-run3-labels` | Base frames (723) + labels + contact sheets: 792 files, 217,924,941 B | basename+size, 0 mismatch |
| `ts1-dinner-frames` | Dinner-rush frames: 521 files, 96,494,841 B | file-by-file vs local, 0 mismatch |
| `ts1-run3-clips-dinner` | 13 dinner mp4s + 7 manifests: 363,904,164 B | byte-exact |
| `ts1-run3-clips-supa` | Supladoz long clips A (0700–1700): 21 .ts, 3,486,931,657 B | byte-exact |
| `ts1-run3-clips-supb` | Supladoz long clips B (2200–0130): 17 .ts, 3,116,081,308 B | byte-exact |
| `ts1-run2` | Run-2 backup (ckpt + logs + demos): 19 files, 451,251,281 B | byte-exact |
| `ts1-run3-ckpt` | Run-3 checkpoints (best/final/ep4/ep9 + history): 252,103,859 B | byte-exact |

Notes:
- Run-5 checkpoints are NOT on Kaggle — they are in the Drive zip below.
  (They also exist in the run-5 kernel outputs, 11.27 GB zip, kernel
  `zainislamicstudio/ts1-run5-gpu-14-epochs`.)
- Run-4 checkpoints: webmasensei's Drive (Colab folder) + `run4-ep9/best.pt`
  in the Drive zip below. Not verifiable from the muhammedakbar291 account.
- `ts1-run6-teacher-labels` does NOT exist — run 6 stopped before labeling.
- 19 Nov archival (21 STT datasets, 22.54 GB) is STT, not TS1 — present on
  the same Kaggle account, out of scope here.

## Checkpoints + footage — Drive (muhammedakbar291@gmail.com)
Folder: `TS1 snapshot` (created 23 Nov 2026) —
https://drive.google.com/drive/folders/1dJyn8npVk1u9PIeyOV6ShC-Hsexywpd4
All three uploads verified byte-exact by size, 23 Nov 2026.
- `ts1-checkpoints-run5-run4.zip` — 630,337,274 B: run-5 checkpoints (best.pt ep13
  + ep1/3/5/7/9/11/13 + final.pt + history.json, 544 MB) + run4-ep9/best.pt
  (63 MB). Best model: run 5 best.pt — val mAP@0.5 0.5232 @ ep13
  (person 0.5058, chair 0.3857, table 0.6781); live wide-view recall ~5%.
- `ts1-reports-footage.zip` — 368,662,945 B (817 files): footage-test/ (retest reports, demo
  frames, eval clips — EVAL ONLY, never training data) + test_footage/ (4
  mp4s + SOURCES.md) + run3/run5 sidecars (contact sheets, teacher-check,
  oid-sample, TableMate annotation jsons, manifests, upload logs) + run6
  aug-samples + smoke log/manifest.
- `ts1-frames-full.zip` — 524,552,324 B (2,747 files): full local `run5-data/frames/` (2,702
  jpgs, 15 streams) — superset of the 2,613-frame Kaggle tar (extra: BL
  crops + un-thinned frames). Included so nothing local-only is lost.

## Deliberately NOT backed up
- `.venv/` (1.3 GB, recreatable), `.tmp-kaggle/` (empty), `run3-data/coco/`
  (empty), `run6/labels/` (empty), `run5/teacher-frames-flat/` (empty).
- `.tmp-tpu-smoke/ckpt/final.pt` + `.tmp-run4-512/ckpt/final.pt` (identical
  62,997,799 B epoch-0 staging weights, val mAP 0.0 — not real checkpoints).
- `run6/smoke-output/frames_data/frames/` (479 MB — copy of the Kaggle
  raw-frames set; manifest + log + script are in the Drive zip).
- `run3-data/roboflow/omran/` (7.5 MB, DROPPED — Shutterstock watermarks;
  kept in Drive zip anyway with this note) — the 368 MB TableMate source zip
  is redundant with the extracted TableMate set on Kaggle (ts1-run3-extras).

## Restore order
1. Code: clone this repo. 2. Data: download the Kaggle datasets above
   (reassemble tar parts with `cat`). 3. Checkpoints/footage: Drive zips.
   4. Checkpoints load with `train.py` (run 2/3/4/5) / `train6.py` (run 6,
   P2 — different params, 5,391,308).
