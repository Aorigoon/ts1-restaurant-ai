# TS1 — Chair-level occupancy test (best.pt, ep14)

**Scope (Zain, 2026-11-15 22:41):** table detection alone is not enough —
for every table, detect its chairs and whether someone is SITTING on
each chair. This test builds that chair-level logic and measures it on
the existing 4 footage clips (197 frames, 1 fps, threshold **0.2** —
at 0.3 no tables/chairs are detected at all).

**Headline: the logic works, the detection doesn't.** In 197 frames,
only **1 chair** was ever linked to a table — and it was wrong (false
table + false chair). Tables and chairs are almost never detected in
the same frame, so there is nothing to associate. Chair recall measured
by eye is **~2%** (1 of 57 visible chairs in 12 sampled frames).

## Association rules (in `chair_occupancy.py`)

- **Chair → Table:** a chair belongs to a table if the chair box
  intersects the table box expanded by 25% on every side. Ties go to
  the table with the largest intersection area. No match → "unlinked"
  chair (its table was not detected).
- **Person → Chair (seated):** a chair is OCCUPIED if a person box
  covers ≥ 20% of the chair box area (`SIT_OVERLAP = 0.20`).
- **No chairs:** a table with zero detected chairs reports **"chairs
  not detected"** — it never claims EMPTY from missing detections.

## Per-clip results (@0.2)

| Clip | Frames | Tables | Chairs | Linked | Unlinked | Occ | Empty | Tables w/o chairs |
|---|---|---|---|---|---|---|---|---|
| NYC street_1 | 60 | 1 | 8 | 0 | 8 | 0 | 0 | 1 |
| NYC street_2 | 60 | 0 | 3 | 0 | 3 | 0 | 0 | 0 |
| NYC closeup | 32 | 2 | 5 | 1 | 4 | 1 | 0 | 1 |
| LA empty patio | 45 | 3 | 20 | 0 | 20 | 0 | 0 | 3 |
| **Total** | **197** | **6** | **36** | **1** | **35** | **1** | **0** | **5** |

- Frames containing a table: **6 of 197 (3.0%)**. Frames containing a
  chair: **22 of 197 (11.2%)**. Frames containing **both: 1**
  (closeup t=12) — and both detections there are false positives.
- 5 of 6 tables report "chairs not detected". The LA table at t=15–17
  (true positive, 0.24–0.25) has 0 chairs in those frames, even though
  ~2 chairs are visible behind it.

## Why nothing links: temporal non-overlap

Tables and chairs are detected in **adjacent but non-overlapping**
time windows, not the same frames:

- **LA patio:** tables at t=15–17 (0 chairs); chairs at t=18–27
  (2 stable chairs/frame, 0 tables). The camera moves between shots,
  so the two classes are never co-detected.
- **street_1:** table at t=33; chairs at t=0, 15, 43, 47, 49, 52.
- **closeup:** table at t=1 (0 chairs); table+chair at t=12 (both FP).

Per-frame association is the wrong layer until both classes are
detected reliably in the same frame. What could bridge it is **temporal
persistence** (remember the table from t=15–17, match chairs from
t=18–27) — i.e. a tracker, not single-frame logic. Not built here;
it needs reliable per-frame detection first anyway.

## Association accuracy (eyeballed)

- **The 1 linked chair (closeup t=12, OCCUPIED) is WRONG.** The
  "table" box covers empty sidewalk (known FP from the CCTV test) and
  the "chair" box covers a seated person's legs at the frame edge —
  no chair at all. The logic did what it was told; all three inputs
  (table, chair, person overlap) were wrong.
- **Person→chair (sit) rule: unvalidated.** No true-positive chair
  ever received a sit verdict in this test. The four
  overlap-≈1.0 cases sit on false-positive chairs (e.g. street_1 t=47,
  where all 3 "chairs" are a utility box, a road barrier and a banner).
- **One bright spot — LA t=18–27:** 2 stable chairs/frame, and the
  t=20 frame confirms both boxes are REAL black metal chairs. When
  chairs are large and close, the model finds ~2 of 4 consistently
  (scores 0.21–0.25). But the big central table in the same frames
  goes undetected, so the chairs stay unlinked.

## Chair bottleneck — manual count (12 frames, counted by eye)

| Frame | Chairs visible | Chairs detected |
|---|---|---|
| street_1 t=10 | 8 | 0 |
| street_1 t=20 | 10 | 0 |
| street_1 t=40 | 0 (camera on ground — control) | 0 |
| street_2 t=10 | 8 | 0 |
| street_2 t=20 | 8 | 0 |
| street_2 t=40 | 10 | 0 |
| closeup t=5 | 0 (street, no dining — control) | 0 |
| closeup t=10 | 0 (3 diners, chairs hidden behind planter) | 0 |
| closeup t=20 | 5 | 1 |
| LA t=5 | 3 | 0 |
| LA t=15 | 2 | 0 |
| LA t=30 | 3 | 0 |
| **Total** | **57** | **1** |

**Chair recall ≈ 1.8% (1/57).** Counts are conservative — only clearly
identifiable chairs; ambiguous/occluded ones excluded. The 2 control
frames correctly yielded 0 detections (no false positives there).
This matches the val mAP story (chair 0.066, weakest class) and is
worse on outdoor footage than on COCO val.

## Honest assessment

**What works:** the association code itself (rules, linking, honest
"chairs not detected" state, per-table verdicts) is implemented,
tested end-to-end, and behaves correctly given its inputs. Person
detection (751 @0.2) is the only reliable input. The LA t=18–27
window proves chairs *can* be detected when large and close.

**What doesn't:** chair-level occupancy as a product feature is not
possible with this model. Three stacked failures: (1) chair recall
~2%; (2) table recall ~3% of frames; (3) the two are never detected
together, so association has nothing to work with. Lowering the
threshold further would only add false positives (street_1 t=47
already shows chairs firing on barriers and banners at 0.2).

**What run 3 needs for this scope:** outdoor chair/table data is now
the critical path, not the logic. The OID V7 Table-subset +
Roboflow cafe sets (see `../open-data-shortlist.md`) must include
**chairs** prominently — chair was the weakest class (0.066) and is
now the load-bearing one. Also consider: temporal smoothing/tracking
across frames (tables and chairs persist across seconds even when a
single frame misses one), and a seated-person cue as a fallback
(person box low + near table ⇒ occupied chair even if the chair box
is missing). None of that is a substitute for detection that works.

## Files

- `chair_occupancy.py` — association logic + test (reuses
  `../footage_test.py` model/decode)
- `render_extra.py` — renders extra annotated frames from
  `results.json` without re-running the model
- `results.json` — per-frame tables/chairs/persons + verdicts
- `annotated/` — 12 auto-picked frames (3/clip) + 2 extra
  verification frames (`extra_la_..._t020s.jpg` — 2 real chairs,
  unlinked; `extra_..._street_1_t047s.jpg` — 3 FP chairs)
- `manual-count/` — 12 raw frames used for the by-eye chair count

## Notes

- No training, no purchase, no new downloads — existing clips only.
- Two small bugs fixed during the run: a `bool()` cast in the
  annotation picker (an `or` returned a list) and an `np.bool_`
  JSON-serialization error on the `occupied` flag.
