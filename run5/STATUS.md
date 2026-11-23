# TS1 RUN 5 — STATUS (updated 21 Nov ~18:40 PKT)

Goal: distant-table recall 2% → 20–30% on live footage (~89 visible tables).
GPU quota 21 Nov 18:22: **22.42h remaining** / 30h (refresh 28 Nov). Train needs ~6h.

## Step 0 — UPLOAD: DONE
- `zainislamicstudio/ts1-run5-raw-frames` (PRIVATE, ready): 2,613 jpgs.
- `zainislamicstudio/ts1-run5-labeled` (PRIVATE, ready): 22,046 imgs / 207,921 boxes.

## Step 1 — LABEL: DONE (kernel COMPLETE 17:41 PKT, 91 min)
- Kernel: `zainislamicstudio/ts1-run5-teacher-labels-grounding-dino`
- Raw: 174,194 boxes. Clean (score≥0.30, zone+NMS): **35,697** (person 16,720 / chair 9,803 / table 9,174).
- Outputs in `run5/labels/` (labels_raw.json, labels_clean.json, labels_stats.json, frames_data/ 479 MB).
- **No output-dataset slug exists** — kernel outputs are NOT auto-published as a dataset.
  Labels were uploaded separately (see below).

## Eye-check + FP filter: DONE (coordinator, 21 Nov ~18:30)
- Rendered 20 sample frames across all 15 streams (`run5/labels/eye-sheet1-dense.jpg`,
  `eye-sheet2-other.jpg`). Verdict: PASS — kept boxes mostly true, but 3 systematic
  fixed-structure FPs found (teacher mistakes counters/booth for tables):
  - Supladoz DJ booth: 468 boxes, median box (317,404,397,315) in 1280x720.
  - Bankerohan glass display counter: 47 boxes, (160,308,508,411).
  - Lodis service counter: 134 boxes, (330,535,445,184) + ALL remaining 167 lodis table
    boxes (green counter FP in every checked frame; no dining tables visible in lodis).
- Filter: dropped table boxes IoU>0.5 vs the 3 regions + all lodis tables.
  **Dropped 816 boxes (all scores 0.30–0.45). Final: 34,881 anns
  (person 16,720 / chair 9,803 / table 8,358), 2,604 images with >=1 box.**
- Filter verified visually (`run5/labels/eye-filter-verify.jpg`, `eye-lodis-clusters.jpg`,
  `eye-bankerohan-cluster.jpg`): booth/counter boxes gone, real tables kept.
- Filtered file: `run5/labels/labels_clean_filtered.json` (kernel original kept as
  `labels_clean.json`).

## Teacher-labels dataset: DONE
- `zainislamicstudio/ts1-run5-teacher-labels` (PRIVATE, ready): labels_clean.json
  (4,943,552 B = the FILTERED file) + labels_stats.json + README.md. Byte-exact.

## Step 2 — MERGE: v1 FAILED, root cause FOUND + FIXED, **v2 PUSHED 19:25, RUNNING**
- Merge v2 pushed by parent 21 Nov 19:25 PKT ("Kernel version 2 successfully pushed") after Zain chose "Abhi push karo". Status RUNNING at 19:26 (single gentle status call, no 429). Monitor `run5/monitor_merge_run5.sh` launched 19:26 (poll every 12 min, downloads outputs on COMPLETE). Fresh agent (this run) continues: download → verify counts → upload ts1-run5-data → train → retest.
- **v2 COMPLETE 19:38 PKT (~13 min). Kernel's own cell-6 asserts ALL PASSED** (counts == base + expected, per-class, jpg counts) — merge verified on Kaggle: train 143,245/1,098,557, val 8,312/62,842.
- **Download ABANDONED 19:41 (deliberate):** `kaggle kernels output` downloads ~50k files one-by-one (~50/min → hours); kernel output also includes extracted input datasets (~10 GB+), not just out/. Monitor killed, partial download deleted (expected.json recovered to run5/expected.json).
- **LOCAL MERGE instead (deterministic script, same inputs):** run-3 base verified local (train 121,877/890,524, val 5,542/40,971; extras 3,590/542); teacher labels byte-exact (4,943,552 B); all 2,613 teacher frames resolved + dimension-checked (0 mismatches; foodhaus symlinks → BL crops, correct). Local merge running 19:4x → run5/merge-local/; counts will be verified against expected.json (must match kernel exactly) before upload as ts1-run5-data.
- **LOCAL MERGE VERIFIED 19:5x:** EXIT=0, merged train 143,245/1,098,557, val 8,312/62,842 — EXACT match with kernel. Per-class all 6 match expected.json; extra jpgs train 24,958 / val 3,312; 267 empty images dropped; 0 errors. Output 5.5G (train JSON 563 MB).
- **DATASET UPLOAD (ts1-run5-data):** v1 created but only manifest.json (CLI skips folders without dir-mode). v2 uploading with `-r zip` (run-3 proven path) + TMPDIR=run5/tmp-zip. Freed ~3.9G redundant staging first (kaggle/gpu/output, 2× _output_.zip copies, kaggle-run3-gpu/coco dupes, kaggle-extras, merge-output JSON dupes — all verified duplicates, originals kept on Kaggle + locally). Disk 97G used before upload.
- **v2 upload FAILED 21:0x (SSL EOF on 4.84GB extra_images.zip after 1h07m)** — known large-single-file failure (AGENTS.md: split ≤800MB). Temp zip auto-cleaned; disk back to 97G; dataset status still "ready" (v1 intact).
- **v3 = TAR PARTS (uploading):** streaming tar→split, 8 parts (7×750MB + 302MB), verified round-trip (28,277 entries; train 24,958 / val 3,312 jpgs; 2 JSONs; manifest). Train notebook rebuilt (build_train_run5.py) with tar-parts extraction in setup cell (cat parts → tar -xf to /kaggle/working/run5data/). Disk 102G during upload — delete merge-local/ + upload-parts/ (~11G) after v3 verifies ready.
- **v3 UPLOAD DONE + VERIFIED 22:1x:** all 8 parts, byte-exact sizes (7×786,432,000 + 316,672,000), status ready. (First attempt killed by VM reboot at 6/8 parts; relaunched with nohup, finished clean.) merge-local/ + upload-parts/ deleted (~11G freed; disk 95G). GPU quota 19.50h remaining (train ~6h) — gate passed.
- **TRAIN PUSH BLOCKED 22:23 — Kaggle "Maximum batch GPU session count of 2 reached".** Slots held by faceblur-v1-train-detection-only (RUNNING since 19:26) + bg-removal-v21-gpu (QUEUED since 19:02). Retry loop running (run5/push_train_retry.sh, attempt every 20 min, max ~8h); attempt #1 failed as expected. Push succeeds when a slot frees (likely after faceblur finishes → v21 runs → v21 finishes).
- **TRAIN PUSHED 01:05 PKT 22 Nov (attempt #3 after VM reboot relaunch)** — "Kernel version 1 successfully pushed", status QUEUED. (VM rebooted ~23:44, killing the first retry loop; relaunched 00:25.) Monitor running (run5/monitor_train_run5.sh, poll every 15 min, max ~10h). Train ~6h GPU once RUNNING; NaN guard aborts → kernel ERROR, caught by status polling.
- **TRAIN RUNNING since 02:57 PKT 22 Nov** (poll #6; still RUNNING 03:12 — past the ~10-min setup, so tar extraction + count asserts passed). ETA ~09:00 PKT for 14 epochs. Mid-run progress check (history.json via one outputs download) planned ~04:00.
- **Mid-run progress check NOT possible (04:15):** `kaggle kernels output --file-pattern` returns nothing on a RUNNING kernel (verified with train.py, which definitely exists in /kaggle/working/). history.json is written only at checkpoint saves (every 2 epochs, train.py:958-962). Status polling is the only signal — RUNNING = healthy, ERROR = NaN guard aborted. Monitor will download everything on COMPLETE. ETA uncertain: ~05:00 (7 min/epoch) to ~09:00 (25 min/epoch).
- **TAKEOVER 22 Nov 04:54 (fresh coordinator — previous died ~04:53, likely VM reboot):** monitor relaunched (pid 24612, poll #1 04:54 = RUNNING). Retest scripts prepped in footage-test/run5-retest/ (run5_retest.py + render_demos.py, adapted from run-4, ckpt run5/train-output/checkpoints-run5/best.pt). Backup status polls every ~30 min by coordinator.
- **VM REBOOT ~05:44 PKT:** monitor + coordinator backup sleep-check both killed (last monitor poll 05:39 = RUNNING). Monitor relaunched 05:45 (pid 2531, poll #1 = RUNNING). Kernel unaffected, still RUNNING 05:45. Backup check re-armed.
- **TRAIN COMPLETE 06:45 PKT (14/14 epochs, no NaN):** loss 1.665 → 1.056, finite throughout. **Best val mAP@0.5 = 0.5232 @ ep13** (person 0.5058, chair 0.3857, table 0.6781) — vs run-4 ep9 0.4409. **Chair mAP 0.073 → 0.386 (5× jump!)**; table val 0.719 → 0.678 (val set now harder — includes run-5 distant frames; live retest decides). Full history in kernel log (train-output/ts1-run5-gpu-14-epochs.log). best.pt = ep13.
- **OUTPUT DOWNLOAD (in progress):** kernel-output listing returns ONLY _output_.zip (11.27 GB) — no per-file download possible (targeted-download script tried, listing has 1 file). Monitor downloading; **VM reboot ~07:43 truncated the 9.3 GB partial file — download restarted from 0 at 07:44** (monitor relaunched, pid 1756). ~941 MB at 07:46, ~2.5 MB/s → ETA ~08:50. Checkpoints needed from zip: checkpoints-run5/best.pt + history.json.
- **DOWNLOAD DONE 08:55 PKT (11,266,839,130 B, byte-exact).** Checkpoints + demos extracted; 11 GB zip deleted. best.pt verified (ep13, best_map 0.5232, 5,227,211 params, forward@512 OK).
- **RETEST DONE 22 Nov ~09:10 (same footage, 512, @0.2):** eye-verified distinct TRUE tables **4 stable (+1 flicker) / 89 (~5%)** — run 4: 2/89 (~2%). **TARGET 20–30% MISSED.** Marunuma 2 (NEW — foreground CLOSED tables, max 0.52), Lyn's 0 stable (counter FP STRONGER: 44/60 @0.3, max 0.62), Supladoz 2 (same fg; DJ booth FP persists ~21/60). Distant tables still 0 everywhere. Close-up recall way up (222 vs 4 raw; street_2 5 true in one frame) but precision down (pavement/torso FPs). Chair val mAP 5× (0.073→0.386). Latency 545 ms end-to-end (within 1 fps). Full analysis: footage-test/run5-retest/RESULTS.md. **Run 6 needs:** sliced teacher labeling (teacher misses distant tables itself), P2 level, counter class, >25%-frame inference filter, copy-paste augmentation.
- Kernel `zainislamicstudio/ts1-run5-merge` v1: RUNNING 18:29, **ERROR by 18:41 PKT** (~12 min).
- **Root cause (proven locally, no log needed):** `merge_run5.py` built its category
  remap from ALL categories in each JSON's `categories` list — including 91
  (dataset, split, category) entries with ZERO annotations (Roboflow project-level
  categories like 'Table-Occupancy', 'waiter', 'plate') that are not in the classmap.
  It raised `SystemExit("... category 'Table-Occupancy' missing from classmap")` on
  the FIRST dataset (abhirams-table-occupancy). The setup cell passed because it only
  looks up categories that HAVE annotations (USED-but-unmapped = 0, verified).
- **Fix applied** in `run5-code/merge_run5.py`: remap only covers categories with
  >=1 annotation in that split (`used_cids`); unused categories skipped. Local smoke
  test across all 28 datasets + OID: **0 trips** (was 91). Also verified: all 21,792
  labeled image paths exist, 0 teacher frames missing, 0 cross-split dup filenames,
  0 COCO-pattern filenames in the pool.
- **v2 notebook rebuilt** (`kaggle/merge-run5/merge.ipynb`, contains the fix +
  `ts1-run5-teacher-labels` mount). Push with:
  `~/workspace/stt-project/.venv/bin/kaggle kernels push -p kaggle/merge-run5/`
  (creates version 2 of the same kernel).
- **429 NOTE:** the merge monitor hit a Kaggle API 429 (~19:00 PKT) by paging the
  output listing ~93x in seconds. Per the rate-limit rule this agent attempt makes
  NO further Kaggle calls — the v2 push + monitoring must be done by the parent or
  a fresh agent (the 429 was a per-minute limit from aggressive paging, long cooled
  off by now; a single push is safe).
- Monitor log: `run5/monitor_merge_run5.log`. Partial download deleted (137 MB).
- Expected extras (from v1's expected.json, kernel's own recompute): train 21,368
  imgs / 208,033 anns; val 2,770 / 21,871. Merged totals if v2 succeeds: train
  143,245 / 1,098,557; val 8,312 / 62,842.

## Disk quota — FIXED 21 Nov ~19:05 PKT
- VM writes to ~/workspace FAILED with Errno 122 (Disk quota exceeded) at 105G used
  despite df showing 45G free (quota trips ~105G; /tmp unaffected). Freed ~6G by
  deleting redundant TS1 staging (run5-upload tar parts/stage 5.1G, run5/labels/
  frames_data 479M, partial run5/merge 137M, run5-data/oid-work CSVs 2.2G) — all
  data safe on Kaggle and/or in run5-data/datasets/. Now 99G used, 500 MB write
  test PASSES. **Warning: only ~6G headroom** — the ~5G merge-output download +
  dataset upload will need careful staging (stream tar|split, delete as you go)
  or more cleanup before downloading.

## NEXT (after merge COMPLETE)
1. Verify merged counts vs expected.json (exact match required).
2. Upload merge output (`out/`) as PRIVATE dataset `zainislamicstudio/ts1-run5-data`
   (merged_annotations + extra_images + manifest.json; ~5 GB, split ≤800 MB parts).
   The merge kernel does NOT publish a dataset itself.
3. Push train kernel (`kaggle kernels push -p kaggle/train-run5/`): 14 epochs, 512,
   batch 16, lr 5e-4, --train-subset 48000, --no-resume. ~6h GPU. Watch for NaN.
4. Download best.pt + history.json to `run5/`, retest on live footage, report recall.
