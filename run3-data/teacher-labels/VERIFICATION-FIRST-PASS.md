# TS1 teacher labels — first-pass verification (16 Nov 2026, ~19:35 PKT)

Checked by Muse (not Zain): 5 contact sheets (sheet01 of each stream = 100 frames)
+ score analysis of `labels_raw/labels_raw.json` (22,467 boxes, 520 frames).

## Verdict: RAW labels are NOT train-ready. Cleaning will cut ~75% of boxes.

### Numbers (from labels_raw.json)
- Person 4,851 — median score 0.30; 1,372 boxes >= 0.50 (28%). Best class.
- Chair 9,190 — median 0.21; only **1 box >= 0.50**; 7,407 (81%) below 0.30.
- Dining table 8,426 — median 0.21; only 70 >= 0.50; 7,455 (88%) below 0.30.
- **390 table boxes cover >25% of the frame** (zone boxes, not tables).
- Median **44 boxes/frame** (max 95) — scenes hold ~2–8 real objects.

### What the sheets show (consistent on all 5 streams)
- **Person (high score) mostly correct:** cook/worker behind counter 0.6–0.8,
  standing people in Felve's 0.65–0.83. Low-score person boxes (0.15–0.30)
  are FPs on posters/menu boards (faces in print) and in doorways.
  Marunuma (empty hall, 0 people) still has person 0.15–0.24 boxes = pure FP.
- **Table boxes are loose zones:** Lyn's/Sisig — big 0.41–0.46 boxes cover the
  whole food counter, not individual tables; Marunuma — 0.34–0.37 boxes cover
  the whole hall. Same table appears as 3–5 overlapping boxes (0.15–0.46).
  Felve's is best: dark table 0.48–0.54 tight, green table 0.27–0.29 OK.
- **Chair boxes are clutter:** same green plastic chair gets 3–4 overlapping
  boxes; dense 0.15–0.25 clusters on shelves, stage truss/lights (Supladoz),
  menu boards (Sisig). Only ~1 chair box in the whole set scores >= 0.50.
- **Duplicates everywhere:** IoU>0.5 dedupe in the pipeline did not stop
  near-duplicate boxes at different scales/positions.

### Cleaning plan before run-3 merge (Muse's work, not Zain's)
1. Drop all boxes with score < 0.30 (keeps ~3,500 of 22,467).
2. Drop table boxes covering >25% of frame (390 boxes).
3. Stronger NMS per class (IoU 0.5) to kill overlapping duplicates.
4. Re-make contact sheets from the cleaned set and spot-check again.
5. Do NOT merge raw labels into run-3 training data as-is.

### What Zain needs to do
Nothing — unless he wants to eyeball the sheets himself. No new data needed
from him for this step. (His restaurant-clip offer from 14:15 PKT is still
open and still valuable for diversity, but it is not blocking cleaning.)
