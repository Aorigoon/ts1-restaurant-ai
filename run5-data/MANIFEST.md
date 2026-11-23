# TS1 run-5 data pool — MANIFEST

**Day:** 2026-11-18 → 19 Nov 10:13 PKT (data-collection day, Zain's instruction
10:10 + direction update 10:13 — full 24h, deadline tomorrow 10:13).
**Target:** 10–12 GB of good new training data (tables + chairs + PERSON, with
occupancy). Counter class DROPPED (only class dropped). **Quality over
padding:** junk/bad frames must be cleaned out — do not pad with duplicates
or dark/blurry frames.
**Tonight:** train together on model.com big GPU ($30 credits reset this evening).
**Disk at start:** 56 GB free. Stop new captures if free < 15 GB.

**TARGET (Zain, 17:02): after tomorrow's run-5 training, distant-table recall
must go 2% → 20–30%** (same live footage as run-3/4 retests: ~89 visible
tables, so ~18–27 caught). 90% NOT needed tomorrow; 20–30% progress is the
goal. Launch target 1–2 months. **Implication: DISTANT/SMALL tables are the
top data priority** — wide views with many small tables beat busy close-ups;
keep distant-table frames even if empty; OID eye-check must count the
distant-vs-closeup split.

**CLOSED tables (Zain, 17:04): chairs UPSIDE-DOWN on tables = table exists
and is CLOSED.** Occupancy states are now THREE: FREE (khaali, khula),
BOOKED (koi baitha hai), CLOSED (band — kursiyan ulti). Collect chairs-up
frames (early morning / late night), tagged separately in `frames-closed/`
— teacher (Grounding DINO) is WEAK here (Marunuma recall ~25%), so these
labels need human eye-check at labeling time. Existing Supladoz pool has
ZERO chairs-up frames (checked 17:05 — chairs placed normally). Display of
3 states is post-run-5 work; today only data. Open modeling question for
the training session: how CLOSED is detected (chairs-up pattern vs signal).

**BUSY/OCCUPIED balance (Zain, 17:04):** most data so far is empty/closed
halls (Supladoz base captures, Marunuma). Prioritize crowded / dinner-rush /
people-sitting frames + streams. Dataset needs BOTH empty and occupied
tables. Dinner windows: Davao/Thailand 15:00–17:00 PKT (ending), US lunch
22:00–23:00 PKT, US dinner 05:00–06:00 PKT Thu.

## MIX — FINAL (Zain's targets 40/30/20/10, measured 19 Nov 06:40)
Pool = 24,659 images/frames. Stream frames are precisely tagged; datasets
are dominant-class estimates; OID train uses the busy proxy (≥1 person box)
+ validation sample splits. Figures are honest approximations, not padding.

| Category | Target | Final (approx.) | Verdict |
|---|---|---|---|
| BUSY (people sitting, dinner rush, occupied) | 40% | ~9,900 (~40%) — streams 1,612 + datasets ~5,552 + OID ~2,700 | ✓ ON TARGET |
| EMPTY HALL (empty tables, clearly visible) | 30% | ~6,000 (~24%) — streams 751 (incl. 723 Supladoz) + datasets ~2,575 + OID ~2,700 | ~ CLOSE (mixed bucket holds more empty halls) |
| CLOSED (chairs upside-down on tables) | 20% | **0 (0%)** | ✗ MISSED — see below |
| OPEN STREET / OUTDOOR CAFES | ~10% | ~1,100 (~4–5%) — streams 250 + OID ~800 + SFU 13 (+ hotel-outdoor portion uncounted) | ~ SHORT (likely undercounted; patios + terraces) |
| Mixed / unclassified (no occupancy signal) | — | ~7,700 (~31%) — datasets ~3,082 + OID ~4,600 | — |

**CLOSED = 0 — the one hard miss.** Both stream workers probed all night:
Marunuma chairs DOWN at 21:07, 05:57, 08:26 JST; Davao venues open late /
24h; all 5 US venues + Nepal show chairs placed normally at pre-opening.
The 16 Nov chairs-up sighting was a brief between-services window
~15:00–17:00 JST (11:00–13:00 PKT) — AFTER this run's deadline.
**Follow-up capture DONE 19 Nov 11:00–12:58 PKT — MISS.** Full window
captured (114.9 min, 12 segments, 230 frames @1/30s), 18 frames eye-checked
spanning 14:59–16:57 JST — chairs DOWN the entire time, hall empty,
tabletops visible. Video deleted (~691 MB freed); 10 sample frames kept
as evidence in `frames-closed/marunuma_20261119/` + README.md (NOT CLOSED
training data). Key learning: on 16 Nov chairs were UP at ~15:58 JST in
this same stream, today at the same time DOWN — the window is NOT a
reliable daily occurrence (venue schedule / cleaning day). Next attempt:
a European café that stacks chairs at closing, or another Marunuma day —
do not keep re-capturing this window expecting it to repeat. Do NOT fake
it — the 20% target stands open for the next collection round.

**Workers:** (1) live streams APAC/general — DONE 05:15; (2) public datasets
— DONE 13:10; (3) live streams ME/SA/EU/Americas — DONE 06:30; (OID) — DONE
18:48 + coordinator spot-check 05:20. **ALL COLLECTION COMPLETE 06:30 PKT
Thu 19 Nov — this manifest is FINAL.**

## Running total (FINAL, 06:40 PKT)

| Category | Images / frames | GB on disk | Status |
|---|---|---|---|
| Existing pool — Supladoz base frames (723, copied) | 723 | 0.12 | DONE (raw, unlabeled) |
| Existing pool — Supladoz long videos (R1–R5, in teacher-labels/clips/) | — | ~6.5* | DONE (raw video, frames extracted) |
| NEW — live-stream frames (FINAL, 06:30) | 1,890 kept (w1 1,230 DONE + w3 660 FINAL) | 0.52 frames + ~0 video (raw deleted per policy) | worker 1 DONE 05:15; worker 3 DONE 06:30 |
| NEW — public datasets (FINAL, 13:10) | 11,222 | 1.01 | DONE — 28 datasets, all CC BY 4.0, verified |
| NEW — OID V7 Table (FINAL, 18:48 + spot-check 05:20) | 10,824 | 3.2 | DONE — filtered pull, spot-check PASS |
| OID work files (V6 CSV intermediate, NOT training data) | — | 2.2 | keep for now (re-filtering possible) |
| **Total pool (run5-data/ on disk)** | **24,659** | **~7.1** | |
| **New today (on disk, excl. OID-work intermediate)** | **23,936** | **~4.7 / 10–12 GB target** | |

NOTE on GB: workers DELETE raw video after extracting frames ("frames kept,
video deleted to stay under quota"), so on-disk GB UNDERSTATES total data
captured — worker 1 alone captured ~14.2 GB of video (1,301 min); worker 3
captured ~4.65 GB (622.9 min), also deleted after extraction. The honest
training-value measure is IMAGES + FRAMES: **24,659** on disk (11,222 public
datasets + 10,824 OID + 1,890 new stream frames + 723 Supladoz base).

## Sources

### 1. Supladoz Restobar, Davao — base store (EXISTING, 17 Nov)
- Stream: https://www.youtube.com/watch?v=9oo2RUH7nE4 (intentionally public)
- 5 long captures R1–R5: 40 + 60 + 110 + 120 + 32 min ≈ 362 min video
- 723 frames @1/30s in `frames-base-supladoz/` (manifest:
  `frames-base-supladoz/base_frames_manifest.json`)
- Content: same camera, ~35 tables, mostly EMPTY hall (dinner rush never
  materialized) — distant-table data, but almost no occupied examples.
- License: training use per approved plan; frames stay local + private
  datasets; NO redistribution, never publish.
- Status: RAW (unlabeled). Labeling tonight on the big GPU (Grounding DINO).

### 2. New live streams (TODAY — workers 1 + 3)
**Worker 1 — DONE 05:15 PKT (final report verified from disk): 1,230 kept
frames** (2,603 raw → 1,373 near-identical dupes removed; 0 dark/blurred/
corrupt), ~1,301 min video captured (~14.2 GB cumulative, deleted after
extraction), 7 streams. Per-stream kept: Lodi's Eatery Davao 179 (LOW
distant density), Lyn's Sisig servery Davao 322 (MEDIUM, best occupied),
No Stress Koh Samui 115 (MEDIUM, outdoor, mostly empty), Bankerohan Eatery
Davao 307 (LOW), Lyn's Food Haus QUAD BL crops 226 (HIGH — ~10 tables/frame
outdoor court; count ONCE via BL crops, quad originals source-only), Banyan
Food Market Koh Samui 53 (**HIGHEST — 15–20 tables/frame, wide elevated,
occupied, dinner rush**), Marunuma Japan 28 (HIGH count 40+ tables/frame,
empty hall, 3 lighting states — fresh captures only, test clips untouched).
Mix (w1): BUSY 1,087 (88.4%) · EMPTY 28 (2.3%) · CLOSED 0 · STREET 115
(9.3%) — dedupe compresses static empty halls hardest; honest numbers.
Tags: `worker1/tags.json`. **CLOSED = 0** — 6 probes all night negative
(Marunuma chairs DOWN at 21:07, 05:57, 08:26 JST; Davao venues open late /
24h, no chair stacking). The 16 Nov chairs-up sighting was a brief
between-services window ~15:00–17:00 JST (11:00–13:00 PKT) — AFTER the
09:00 deadline; needs a follow-up capture or a European café. 13 streams
rejected (eye-checked). Environment: 11 VM reboots overnight, btrfs disk
quota (~105 GB trip point), eve1 ~10 min × 5 streams lost (re-captured).
Full detail: `STATUS-streams.md`.

**Worker 3 — DONE 06:30 PKT (final, verified from disk): 660 kept frames**
(tags.json authoritative), 622.9 min video captured (~4.65 GB cumulative,
deleted after extraction per policy; manifests kept). Per-stream kept:
Nepal Milan terrace 63 (43 busy / 20 street; 3 small/distant tables),
Schooner Wharf Key West 128 (120 busy / 8 street; ~8–10 tables),
Sharky's PCB 95 (72 busy / 23 street; ~10–12 round tables, ELEVATED wide,
day + evening + night), Beach Bar St John 110 (all busy; packed lunch +
dinner), Snook's Bayside Key Largo 64 (all street-outdoor; **HIGHEST
distant density — 15–20 tables/frame, rainy day + night-lit, all empty**),
Hogs Breath Key West 180 (all busy; lunch + happy-hour + dinner, packed),
Elbo Patio Fort Lauderdale 20 (all street-outdoor; rainy empty lunch,
dinner skipped — empty at 18:48 EST, slot redirected to Snook's dinner_b).
Mix (w3): BUSY 525 (79.5%) · EMPTY 0 · CLOSED 0 · STREET 135 (20.5%).
**CLOSED = 0** — pre-opening probes at all 5 US venues (10:26 EST) +
Nepal early morning (06:51 NPT) all show chairs placed normally; none of
w3's 7 venues stacks chairs upside-down on camera. NO good Middle East /
Europe streams exist (30+ queries, 40+ candidates eye-checked, 30+
rejected). Incidents: sandbox write-block 17:12–18:25 (VM redeploy, no
data lost); Schooner happy-hour FAILED (primary NOT LIVE + duplicate HLS
stalls at exactly 1.5 MB); 4 captures SIGTERM-shortened (all salvaged via
hand manifests); disk-quota EDQUOT 05:36 (btrfs ~105 GB trip point,
retry OK). Full detail: `STATUS-streams3.md`, `WORKER3-STATE.md`.

- Full claim list: `streams/CLAIMED.md` (11 streams).

### 3. Public datasets (FINAL — worker 2 replacement, DONE 13:10 PKT)
- **28 datasets, 11,222 images, 112,897 boxes, 1.01 GB — ALL CC BY 4.0.**
  Verified by coordinator from `dataset-stats.json` (exact match).
  Stats: `dataset-stats.json` / `dataset-stats.md`; state: `WORKER2-STATE.md`;
  interim: `STATUS-datasets.md`. Each dataset dir has README.md + clean-report.
- Search EXHAUSTED across Roboflow Universe, Kaggle, Hugging Face, web/GitHub,
  SFU. Rejected: 17 after download+eye-check (classroom, thermal heatmaps,
  product shots, COCO subsets, watermarked, etc.) + ~75 at thumbnail stage +
  Kaggle license-unknown/LGPL. Full lists in WORKER2-STATE.md.
- Quality: cross-dataset dedup (251 dup images removed), 32-sample watermark QA
  (4 images removed), box-overlay QA on 5 datasets (all GOOD).
- Merge flags: hawker-standing = standing-people ONLY (do NOT merge into
  general person class); sua-seat-detection sparse; jade + hotel are home/hotel
  photos, not CCTV; drop non-TS1 classes at merge (food, dish, QR, umbrella,
  bicycle, decor).
- occupancy-seating: inherited 231 MB zip is TRUNCATED (no COCO JSONs); the
  170 salvaged images were university library photos (rejected) — nothing of
  value lost. Corrupt zip still on disk, flagged unusable, NOT in the 28.
- Worker 2 was killed by a runtime restart at ~11:27 PKT ("restart drain");
  replacement worker verified the inherited 10 + added 18 new, finished 13:10.
- Already owned (NOT counted here): TableMate v2 (3,612 imgs, CC BY 4.0) + COCO.

## OID V7 — COMPLETE (pipeline done 18:48 PKT; spot-check + README by coordinator 05:20)
- **Validation: 598 images, 1,855 boxes, 166 MB. Train (filtered): 10,226
  images, 93,169 boxes, 3.0 GB. Total: 10,824 images, 95,024 boxes, 3.2 GB.**
  Images CC BY 2.0 (approved); annotations CC BY 4.0; attribution.json
  pruned to 10,824 alive images. README: `datasets/oid-v7-table/README.md`.
- Validation eye-check (40 imgs): GOOD dining 15%, JUNK 62.5%, distant
  dining tables 7.5% → blind 5 GB pull REJECTED. Filtered pull (min table
  area ≤0.01 OR ≥3 tables, no billiard) from measured 46,294 train images.
- **Train spot eye-check (coordinator, 20 random images,
  `train-spotcheck.jpg`): PASS** — ~17/20 useful, filter works (lecture
  halls, assembly hall, office atriums, lobbies with many small/distant
  tables). Domain is GENERIC (offices/classrooms/halls), not restaurant —
  diversity supplement, NOT a CCTV replacement.
- Route: S3 mirror works; V6 train CSV works (2.26 GB, in `oid-work/`).
- Mix: BUSY ~15–25%, EMPTY ~25%, CLOSED 0% (OID cannot fill), STREET ~7.5%.

## Locations covered (FINAL)
- Philippines: Davao City (Supladoz, Lyn's Food Haus + Sisig servery +
  QUAD, Lodi's, Bankerohan), + existing Felve's
- Thailand: Koh Samui (No Stress Lamai, Banyan Food Market)
- Japan: Gunma (Marunuma Kogen — fresh captures only)
- Nepal: Ghandruk (Hotel Milan terrace)
- USA: Florida Keys/Gulf (Key West Schooner + Hogs Breath, Key Largo
  Snook's, Fort Lauderdale Elbo Room, Panama City Beach Sharky's)
- Caribbean: St John USVI (Beach Bar)
- Datasets: Indonesia, Singapore, India, Pakistan, Philippines, Brazil,
  Spain, UK, USA + generic web (see dataset-stats.md)
- NOT covered: Middle East / Europe live streams (none exist on YouTube
  for restaurant table-cams — 30+ queries, 40+ candidates checked)

## Labeled vs raw (FINAL)
- LABELED (ready to merge): 28 public datasets (11,222 imgs, 112,897
  boxes, CC BY 4.0) + OID V7 (10,824 imgs, 95,024 boxes, CC BY 2.0 imgs /
  CC BY 4.0 anns) = **22,046 labeled images, 207,921 boxes.**
- RAW (needs teacher labeling on the big GPU tonight): 1,890 new stream
  frames + 723 Supladoz base frames = **2,613 frames.** Grounding DINO
  only (Apache-2.0); clean_labels.py rules (score ≥0.30, drop table zones
  >25% frame, per-class NMS 0.5). CLOSED frames: none collected (see mix).
- Kaggle GPU quota was NOT used (0.32h left, untouched — labeling goes to
  the big GPU tonight, not Kaggle).

## Readiness for tonight's training (run 5, model.com big GPU)
- Pool is COMPLETE and verified: 24,659 images/frames, 207,921 labeled
  boxes + 2,613 raw frames awaiting teacher labels.
- Distant-table core (highest merge weight): Banyan 53 + Food Haus BL 226
  + Snook's 64 + Sharky's 95 + Marunuma 28 + OID filtered train 10,226.
- Merge flags: hawker-standing = standing-people ONLY (don't merge into
  general person); drop non-TS1 classes at merge (food, dish, QR,
  umbrella, bicycle, decor); count Food Haus ONCE via BL crops (quad
  originals are source-only); OID attribution.json must travel with the
  merge (CC BY 2.0).
- Open items: (1) CLOSED 20% target unfilled — follow-up capture in the
  11:00–13:00 PKT Marunuma JST window or a European café; (2) CLOSED
  detection modeling (chairs-up pattern vs signal) — training-session
  decision; (3) 3-state occupancy display (FREE/BOOKED/CLOSED) is
  post-run-5 work.
- Target check tomorrow: distant-table recall 2% → 20–30% on the same
  live footage (~89 tables, need ~18–27 caught).

## Rules (never break)
- Only intentionally-public streams/webcams. NEVER insecam / unsecured cameras.
- NO Objects365 (academic-only). NO YOLO as teacher (AGPL). Teacher = Grounding
  DINO only (Apache-2.0).
- Test footage (`footage-test/`) is evaluation ONLY — never training data.
- No purchases, no new accounts, no training runs today.
