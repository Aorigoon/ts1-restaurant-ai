# TS1 dinner-rush capture + teacher labeling — STATUS (16 Nov 2026, ~14:35 PKT)

## Captures DONE
- Marunuma clip 1: `clips/marunuma_20261116_1806jst.mp4` (120s) — 40 frames
- Marunuma clip 2: `clips/marunuma_20261116_1830jst.mp4` (120s) — 40 frames
- **Marunuma CLOSED for dinner** (eye-checked 18:01 + 18:31 JST: dark hall,
  chairs upturned, 0 people). No more Marunuma captures. Its 80 frames are
  empty-table / dark-scene data only.
- Frames so far: 80 (in `frames/`, manifest `frames_manifest.json`).

## Streams (5 total)
- Marunuma Japan (Xd5ssXY_BVA) — closed, empty only
- Lyn's Food Haus Davao (6kX0K9u3NTQ)
- Supladoz Restobar Davao (9oo2RUH7nE4)
- **NEW** Lyn's Sisig Beef BBQ Davao (8V-N6xSL_X8) — indoor, ~6-8 tables,
  diners already seated at 17:03 PHT
- **NEW** Felve's Tuna Panga Eatery Davao (LFut0c4sAoE) — small eatery,
  overhead view, 1 occupied table at 17:04 PHT
- Kitchen Caffe (_Ig0jHQ3JuY) — NOT live, skipped.

## Scheduled (runonce crons, Asia/Karachi)
- `ts1-dinner-capture-pht-r1` — 15:05 PKT: 4 PHT streams round 1 (18:05 PHT)
- `ts1-dinner-capture-pht-r2` — 15:45 PKT: round 2 (18:45 PHT)
- `ts1-dinner-capture-pht-r3` — 16:25 PKT: round 3 (19:25 PHT)
- `ts1-teacher-labeling-kaggle` — 16:40 PKT: dataset upload + kernel push +
  monitor + download + contact sheets (90-min timeout)
- Each capture cron runs the 4 parallel 120s captures + extract_frames.py
  and reports to the main chat. Expected total: 14 clips, ~560 frames.

## Why crons, not a background scheduler
A background exec running schedule_a.sh was SIGTERM-killed after ~20 min
(09:08 -> 09:28 UTC) before any capture fired. Timed work now runs via
runonce crons; no long sleeps in background execs.

## Labeling pipeline (pre-built, ready)
- `label_frames.py` — Grounding DINO-tiny, 3 separate class passes with
  trailing " . ", threshold 0.15, 2x2 slicing on the TABLE pass for Marunuma
  only, IoU>0.5 dedupe, COCO out (person=1, chair=62, dining table=67),
  checkpoint every 100 frames, 20-min slicing cutoff. Helpers unit-tested.
- `~/workspace/restaurant-ai/kaggle/build_label_notebook.py` ->
  `kaggle/label/label.ipynb` + kernel-metadata.json
  (kernel zainislamicstudio/ts1-teacher-labels, T4, internet on, private).
- Dataset dir `kaggle-dataset/` with dataset-metadata.json
  (id zainislamicstudio/ts1-dinner-frames, PRIVATE by default).
- `make_contact_sheets.py` — 20 frames/sheet per stream.
- Quota budget: max ~0.5h (quota ~2.0h left; training waits for Sat reset).

## License note (flag for parent)
Streams.md says the TEST clips are evaluation-only (Lyn's/Supladoz channel
terms prohibit copying/distribution; Marunuma is YouTube Standard License).
These FRESH dinner clips are captured for teacher-labeling TRAINING data per
the approved plan (Zain confirmed teacher-labeling as primary). Frames stay
local + in a PRIVATE Kaggle dataset; no redistribution. The labeling cron
must not publish the dataset or kernel.

## If the labeling cron fails
Re-invoke the labeling subagent (session ddd5da64) — it owns this task.
Do NOT re-push the kernel blindly; read the kernel log first.
