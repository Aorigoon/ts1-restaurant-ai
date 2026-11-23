# TS1 RUN 6 — LABELING REPORT (Child A)

Status: **IN PROGRESS** (started 22 Nov 2026 ~09:15 PKT).
Owner: Child A (labeling). Parent owns `run6/STATUS.md` — this file is the
labeling record only.

## 1. Design decision — what run 6 slices and why

Run 5 already sliced, but not enough: table pass only, 5 dense streams only,
2×2 @ 60% crops (1.67× scale gain). Live distant-table recall stayed ~5%.

**Evidence gathered locally before building (all measured, 22 Nov ~09:20):**
- Run-5 cleaned labels (`run5/labels/labels_clean_filtered.json`, 34,881 boxes):
  per-stream table density on SLICED streams was 6.2–17.3 tables/frame
  (marunuma 10.5, banyan 6.2, foodhaus_bl 17.3) vs 0.4–2.6 on NON-sliced
  streams (bankerohan 0.43, sisig 0.51, beachbar 1.30, supladoz 2.53).
  Slicing is the difference — so run 6 slices ALL streams.
- Marunuma (28 frames, sliced in run 5) still has 54 table boxes <1% of
  frame area and only 20 <0.5% — the farthest rows are still missing.
  Eye-sheet of run-5 Marunuma labels confirms visually: the distant table
  rows in the upper half of the frame carry NO boxes at all.
- All frames are 1280×720 except foodhaus_bl (640×360, 226 frames); all
  16:9, so the teacher processor resizes every input (full-frame or tile)
  to the same ~1333×750 — per-detection cost is roughly constant
  regardless of crop size. Smaller crops cost no extra compute per tile,
  only more tiles.
- Run-5 labeling cost (measured): 91 min GPU for 2,613 frames
  (3 full passes + table-only 2×2 slices on 466 frames) ≈ 0.56 s/detection.

**Run-6 config (chosen from the above):**
- TABLE pass: **3×3 grid @ 50% crops** — 2.0× scale gain (a 30 px distant
  table becomes 60 px in-tile), 25% frame overlap, full-frame coverage
  verified (0 uncovered sample points on a 40 px grid).
- CHAIR + PERSON passes: **2×2 grid @ 60% crops** (run-5's table grid —
  these classes are bigger / less recall-critical; chairs val mAP 0.386,
  persons 0.506 in run 5 vs tables' ~5% live recall).
- ALL streams, ALL THREE classes sliced.
- Cost estimate: 20 detections/frame × 2,613 frames × ~0.56 s ≈ **7.3 h**
  at GPU-T4 pace. Fits the 12 h kernel limit; fits TPU budget (19.32 h).
  GPU fallback design (tables 3×3 only, chairs/persons full-frame only ≈
  4.4 h) is documented for reference ONLY — **BLOCKED by Zain 22 Nov
  12:45 ("TPU par kaam kar lo"): do NOT execute without parent approval.**
- Higher teacher resolution: NOT adopted by default — probed once in the
  smoke test (1200 px shortest edge) to measure its cost; slicing already
  gives the 2× scale gain more cheaply.

**Kept from run 5 (proven):** threshold 0.15 recall-first; 3 separate class
passes with trailing " . " in prompts; same-class dedupe IoU > 0.5 across
full-frame + crops; checkpoint JSON every 100 frames; per-stream/per-class
stats. **New:** tile-only metric (kept boxes matching NO full-frame box —
the exact count slicing ADDED, per class and per stream), XLA device
support, split full/tile latency tracking, slice cutoff safety valve
(650 min).

## 2. Quota at start (checked 22 Nov ~09:20 PKT)

| resource | used | remaining | total | refresh |
|----------|------|-----------|-------|---------|
| GPU | 23.65 h | **6.35 h** | 30 h | 28 Nov |
| TPU | 0.68 h | **19.32 h** | 20 h | 28 Nov |

Other kernels at start: faceblur v2 main training RUNNING (1 of 2 GPU
slots), bg-removal v21 COMPLETE (2nd GPU slot free), bg-removal TPU probe
COMPLETE (ran 02:14 PKT today — TPU hardware was available ~7 h ago).

## 3. Tooling built (all validated locally before any Kaggle run)

| file | what | validation |
|------|------|------------|
| `run6-code/label_frames_run6.py` | labeling script (sliced, XLA support) | parses; `tile_origins(2, 0.6)` reproduces run-5 crops exactly; 3×3@50% covers frame fully |
| `run6-code/clean_labels_run6.py` | clean (score ≥0.30, >25% table zones, NMS 0.5) | verbatim copy of run-5 clean (run-5 file untouched) |
| `run6-code/filter_fp_run6.py` | FP filter (3 counter/booth regions + drop-all-Lodis-tables) | **EXACT reproduction**: on run-5 `labels_clean.json` removes exactly 816 boxes (supladoz 468, bankerohan 47, lodis 301) → 34,881 kept; box sets identical to run-5 `labels_clean_filtered.json` |
| `run6-code/render_eye_sheet_run6.py` | eye-check sheets (2-col tiles, SMALL tag on <1% boxes) | renders; test sheets on run-5 labels verified visually (Marunuma: distant rows unlabeled in run 5; Lodis pre-filter: "tables" are counters/prep surfaces — drop-all rule confirmed) |
| `run6-code/smoke_tpu.py` | TPU smoke (warmup + full + 2×2 + 3×3 + hires probe) | parses; verdict logic VIABLE / NOT VIABLE |
| `run6-code/test_label_logic.py` | stubbed-teacher logic test (4 cases) | **ALL PASSED** 22 Nov ~09:55: tile mapping, dedupe, tile-only metric, --slice-classes, --limit-frames. **Caught a real bug first:** PASSES named the table class "dining table" while `--slice-classes` uses "table", so the table pass was never sliced (tile calls 24 vs expected 51). Fixed (PASSES now "table") + full kernel notebook rebuilt + fix verified inside the notebook. |
| Real CPU detection (1 Marunuma frame, local venv, transformers 5.23) | validates the `Teacher` code path before Kaggle | **OK** 22 Nov ~09:58: model loads in 4.5 s (cached), post-process kw `threshold`, 27 raw → 19 kept table boxes in 41.5 s CPU. |
| `run6-code/build_label_notebooks.py` | builds both kernels from the .py sources | both notebooks valid nbformat 4 |
| `kaggle/label-run6-smoke/` | smoke kernel (TPU) | pushed v1 22 Nov ~09:15 — see §4 |
| `kaggle/label-run6/` | full kernel (TPU; `--accelerator gpu` rebuilds for GPU) | built, not yet pushed — see §5 |

Slug lesson (22 Nov): Kaggle derives a NEW kernel's slug from its TITLE,
not the metadata `id` — the smoke push warned and created
`ts1-run6-tpu-smoke-grounding-dino-on-xla` instead of `ts1-run6-tpu-smoke`.
Metadata fixed to the real slug; the full kernel's title was changed to
"TS1 run6 teacher labels sliced" so its slug resolves to the intended id.

## 4. TPU smoke test — ATTEMPT 2 QUEUED (attempt 1 FAILED on infra, not on the model)

**DIRECTION UPDATE (Zain via parent, 22 Nov 12:45 PKT): "TPU par kaam kar
lo" — labeling STAYS on TPU. GPU fallback is BLOCKED: do NOT switch to
GPU without parent approval. If the smoke errors twice, STOP and report
back to the parent with the error + numbers instead of switching.**

- Kernel: `zainislamicstudio/ts1-run6-tpu-smoke-grounding-dino-on-xla`
  (private, TPU, internet on, input `ts1-run5-raw-frames`).
- **Attempt 1 (v1, pushed 22 Nov ~09:15 PKT): QUEUED ~16 h, then ERROR.**
  It started running ~01:11 PKT 23 Nov and died ~90 s in. Log
  (`run6/smoke-output/ts1-run6-tpu-smoke-grounding-dino-on-xla.log`,
  41 KB): env cell OK (torch 2.8.0+cpu, transformers 5.12.1, frames
  extracted OK — 2,613 jpgs, manifest OK), then the worker subprocess
  died with SIGABRT:
  `RuntimeError: TPU initialization failed: open(/dev/vfio/0): Device or
  resource busy; Couldn't open iommu group /dev/vfio/0`, followed by
  `Check failed: InitializeComputationClient() can only be called once.`
  **Root cause (infrastructure, NOT the model):** the notebook's env cell
  called `xm.xla_device()`, which initialized the XLA client in the
  notebook process and held /dev/vfio/0; the worker subprocess then could
  not open the TPU (one process per TPU). Grounding DINO on XLA was never
  actually tested — the subprocess died at `xm.xla_device()` before
  loading the model. TPU burned: ~0.03 h (~2 min). GPU quota also fell
  meanwhile (other projects): 1.30 h remaining at 23 Nov ~02:00.
- **Fix (applied to BOTH kernels via the builder):** the env cell no
  longer calls `xm.xla_device()` — it only verifies the `torch_xla`
  import. The worker subprocess is now the sole XLA user. Verified: 0
  real `xla_device()` calls in either notebook's env cell. (Same gotcha
  may apply to the parent's training probe if it touches XLA in the
  notebook process AND in a worker — flagging for the parent.)
- **Attempt 2 (v2, pushed 23 Nov ~02:03 PKT): QUEUED** at push.
  This is the LAST smoke attempt (max 2): if v2 errors, STOP and report
  to the parent (no GPU fallback without approval). Polling continues
  every 15 min via the chained sleep+check.
- Attempt-1 queue timeline (all QUEUED): 09:16 … 01:03 (see full list in
  the 19:07 / 21:08 / 23:08 updates below); ERROR first seen 01:18 PKT.
  09:16, 09:31, 09:46, 09:58, 10:13, 10:28, 10:43, 10:58, 11:13, 11:21,
  11:36, 11:52, 12:07, 12:22, 12:37, 12:52, 13:07, 13:17, 13:32, 13:47,
  14:02, 14:17, 14:33, 14:48, 15:05, 15:20, 15:35, 15:50, 16:05, 16:20,
  16:35, 16:50, 17:06, 17:21, 17:36, 17:51, 18:06, 18:22, 18:37, 18:52,
  19:07, 19:22, 19:37, 19:52, 20:08, 20:23, 20:38, 20:53, 21:08, 21:23,
  21:39, 21:54, 22:09, 22:24, 22:38, 22:53, 23:08, 23:23, 23:39, 23:54,
  00:17, 00:32, 00:47, 01:03 — then ERROR at 01:18. Queue burns no quota.
  Precedent: run-3 TPU smoke queued ~33 h (Nov) before running.
- **Monitor correction:** the nohup monitor `run6-code/monitor_smoke_run6.sh`
  did NOT run to its 4 h max — it was killed by a runtime SIGTERM cleanup
  ~09:50 (log ends at check #3, 09:46; no process remains). Polling has
  continued via chained 15-min sleep+status execs (each delivery wakes
  this session and re-issues the next check) — that chain is the live
  monitor now and will CONTINUE past 13:15 per the parent's direction.
  One chained check was itself SIGTERM'd mid-sleep (~11:21); the kill
  delivered a wake-up and polling resumed immediately. Parent does the
  13:15 reassessment itself.
- Plan: max 2 attempts. If it errors twice → STOP, report to parent
  (NO GPU fallback without approval).
- **SEQUENCING (parent, 22 Nov ~12:55): Kaggle allows only ONE batch TPU
  session — the smoke holds it while QUEUED (parent's TPU training probe
  push was blocked: "Maximum batch TPU session count of 1 reached").
  Order: (1) smoke, (2) parent's training probe (~10–30 min once
  running), (3) this full labeling kernel. When the smoke completes, DO
  NOT push the full kernel immediately — WAIT for the parent's signal
  (parent pushes the probe first via retry loop; signals me once the
  probe completes). Costs labeling ~30 min; de-risks TPU training
  viability before ~7 h of TPU labeling.**
- Result: _(to be filled — verdict, latencies, box counts)_

## 5. Full sliced labeling — PENDING (DO NOT PUSH until parent signals)

- Kernel: `zainislamicstudio/ts1-run6-teacher-labels-sliced` (built for
  TPU; GPU rebuild available via
  `build_label_notebooks.py --accelerator gpu` — **GPU BLOCKED, do not use
  without parent approval**).
- Config: table 3×3@50%, chair/person 2×2@60%, all streams, all classes,
  threshold 0.15, slice cutoff 650 min.
- Result: _(to be filled — accelerator used, wall time, quota used,
  raw/clean counts, tile-only counts)_

## 6. Clean + FP filter — PENDING

_(to be filled — clean counts, FP removals per stream, Lodis re-verdict)_

## 7. Eye-check — PENDING

_(to be filled — verdict, sheet paths; must confirm distant-table boxes
now appear where run 5 had none, esp. Marunuma + Supladoz)_

## 8. Sliced vs run-5 comparison — PENDING

Run-5 baseline (cleaned + filtered): 34,881 boxes —
person 16,720 / chair 9,803 / table 8,358.
_(to be filled — run-6 counts + deltas, esp. table count vs 8,358)_

## 9. Upload — PENDING

Target: PRIVATE Kaggle dataset `zainislamicstudio/ts1-run6-teacher-labels`
(labels JSON + stats + README), download-back byte-verified.
_(to be filled — slug, sizes, verification)_

## 10. Hours used

_(to be filled — TPU h + GPU h consumed by this task)_
