# OID V7 Table — interim status (2026-11-18 ~17:05 PKT)

Worker: OID subset (run-5 data). Full report due ~09:00 Thu 19 Nov.

## Done
- **Validation downloaded + converted:** 598/598 images, 165 MB.
  Boxes: table 932, kitchen_dining_table 75, chair 383, person 465
  (1,855 total). IsDepiction 122 + IsGroupOf 153 boxes dropped.
  COCO JSON + attribution.json (CC BY 2.0) written.
- **Eye-check DONE (40 random images, read):** verdict in
  `datasets/oid-v7-table/EYE-CHECK.md`.
- **Route solved:** GCS image URLs fail (billing-closed / AccessDenied),
  but AWS S3 mirror `open-images-dataset.s3.amazonaws.com` works.
  V7 train bbox CSV 403s; **V6 train bbox CSV works (200)** — same
  1.74M-image train set; download in progress (~220 MB so far).

## Eye-check verdict (the headline)
- GOOD dining scenes: 6/40 (15%). PARTIAL: 6/40 (15%).
  JUNK/off-domain: 25/40 (62.5%) — pool tables 12.5%, bedrooms 15%,
  close-up/product shots 40%.
- **Distant dining tables: only 3/40 (7.5%).** Distant tables of any
  kind: 7/40 (17.5%).
- **Mix split (40/30/20/10 targets):** BUSY 6/40 (15%, only 2 dining-
  busy) · EMPTY 10/40 (25%, only 2 dining-empty) · CLOSED 0/40 (OID
  cannot fill this) · STREET/OUTDOOR 3/40 (7.5%, all outdoor dining).
  Validation busy proxy: 145/598 images (24.2%) carry ≥1 person box.
- **Unfiltered 25k-image / 5 GB train pull REJECTED** — ~85% padding
  for the distant-table goal.
- **Filtered train pull proceeding instead** (strict subset of the
  approved classes/source): keep images with ≥1 small-area
  Table/Kitchen box (distant tables) or ≥3 table boxes; drop images
  with a Billiard-table box (/m/04p0qw). Threshold set from the
  measured train box-area distribution once the V6 CSV finishes.

## In progress / next (updated ~17:55 PKT)
- V6 train bbox CSV DONE (2.26 GB, complete). Measured: **46,294**
  Table/Kitchen train images (plan's 25k extrapolation was low).
- **Threshold picked from measured data:** min table area ≤ 0.01 —
  matches the 3 eye-checked distant images (0.003–0.012) vs medium
  shots (0.17+). Selection: min_area ≤ 0.01 OR n_tables ≥ 3, no
  billiard box → **10,241 train images** (22% of the 46k).
  Boxes: table 42,128, chair 31,837, person 19,194,
  kitchen_dining 147 (93,306 total). Busy proxy: 2,516 images
  (24.6%) with ≥1 person box; 1,777 crowded (≥3 persons).
  Dropped: IsGroupOf 1,894, IsDepiction 1,051.
- **Train download RUNNING** (detached, pid 6384, ~3 img/s, ETA
  ~55 min, ~2.8 GB expected). Autonomous watcher (pid 7079) will
  then: retry failures once → convert to COCO → run
  clean_dataset.py → prune attribution → write train-pipeline.done.
- Still to do (morning / when pipeline finishes): train spot
  eye-check (~20 images, confirm the filter yields distant tables),
  README.md, final counts, report by ~09:00 Thu 19 Nov.
- Validation COCO re-run with per-image table stats
  (`min_table_area_frac`, `n_tables`) — done.

## Disk
52 GB free at start; OID validation used 165 MB. Hard stop if free
space drops below 15 GB.
