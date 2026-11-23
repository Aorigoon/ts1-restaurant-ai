# TS1 run-5 teacher labels (Grounding DINO-tiny, filtered)

- Source: kernel `zainislamicstudio/ts1-run5-teacher-labels-grounding-dino` (21 Nov 2026),
  Grounding DINO-tiny on the 2,613 raw frames in `ts1-run5-raw-frames` (3 passes + 2x2
  slicing on dense streams), cleaned by clean_labels_run5.py (score >= 0.30, drop table
  zones >25% of frame, per-image per-class NMS IoU 0.5).
- Raw: 174,194 boxes. After cleaning: 35,697. After the fixed-structure FP filter below:
  **34,881 annotations (person 16,720 / chair 9,803 / dining table 8,358), 2,604 images
  with >=1 box of 2,613.**
- Fixed-structure FP filter (eye-verified 21 Nov, coordinator): dropped table boxes with
  IoU > 0.5 vs Supladoz DJ booth (317,404,397,315), Bankerohan glass display counter
  (160,308,508,411), Lodis service counter (330,535,445,184); dropped ALL lodis table
  boxes (green service counter FP in every checked frame; no dining tables visible).
  Total dropped: 816 boxes (supladoz 468, lodis 134+167, bankerohan 47), all scores
  0.30-0.45. See `run5/labels/eye-*.jpg` for the eye-check sheets.
- `labels_clean.json` here IS the filtered file (same filename the merge kernel expects).
  Original kernel output kept locally at `run5/labels/labels_clean.json`.
- License: labels are derived annotations on frames from intentionally-public live
  streams; training use only, not for redistribution.
