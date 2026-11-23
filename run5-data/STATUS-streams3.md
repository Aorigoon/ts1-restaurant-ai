# STATUS — Worker 3 (TS1 run-5, ME / SA / EU / Americas)
FINAL — Thu 2026-11-19 ~06:30 PKT. All captures done; frames extracted,
cleaned, eye-checked and tagged. Final report to parent ~09:30 PKT.

## Final totals
- **660 frames kept** (all eye-tagged, tags.json per stream dir):
  **busy 525 (79.5%) · street-outdoor 135 (20.5%) · empty 0 · closed 0.**
- **622.9 min video captured** (~4.65 GB cumulative) across 7 streams, 23
  captures. Raw .ts deleted after frame extraction per worker policy
  (manifests kept in streams/<name>/*.manifest.json; frames verified).
- Disk: 52 GB free at end (btrfs ~105 GB trip point hit once, 05:36 PKT —
  see below).

## Per-stream final
| Stream | Location | Video | Frames kept | Mix | Distant-table density |
|---|---|---|---|---|---|
| Hotel Milan terrace, Ghandruk Nepal (DfcvfF_qoDU) | South Asia (NPT) | 119.07 min, 921 MB | 63 | busy 43 / street 20 | 3 tables, small/distant — MEDIUM |
| Schooner Wharf Bar patio, Key West FL (tBP1K0VbN6U) | US East (EST) | 90.00 min, 395 MB | 128 | busy 120 / street 8 | ~8–10 tables, mid — MEDIUM |
| Sharky's Beachfront patio, Panama City Beach FL (EYs8y8gOwf0) | US Central (CST) | 135.15 min, 696 MB | 95 | busy 72 / street 23 | ~10–12 round tables, ELEVATED wide — HIGH |
| The Beach Bar, St John USVI (2wqpy036z24) | Caribbean (AST) | 55.00 min, 470 MB | 110 | busy 110 | ~4–6 tables + distant beach picnic tables — MEDIUM |
| Snook's Bayside patio, Key Largo FL (A5xJCVIU3Go) | US East (EST) | 103.68 min, 1.2 GB | 64 | street 64 | ~15–20 tables, ELEVATED wide, many small/distant — HIGHEST |
| Hogs Breath Outside patio, Key West FL (thzfsD7VDFg) | US East (EST) | 90.00 min, 922 MB | 180 | busy 180 | ~6 tables, close-mid — LOWER |
| Elbo Room A1A Patio, Fort Lauderdale FL (bM0GplM_vPY) | US East (EST) | 30.00 min, 130 MB | 20 | street 20 | ~6 tables, close — LOWER |
| **TOTAL** | | **622.90 min** | **660** | **busy 525 / street 135** | |

Capture windows (PKT): Nepal lunch 10:27–12:29 Wed; US night 10:27–10:58
Wed (Schooner/Sharky's); Beach Bar lunch 21:00–21:26 Wed; US lunch
22:03–23:16 Wed; Sharky's lunch_b/c 23:15–00:20; Hogs happy-hour 01:50–02:22
Thu; Beach Bar dinner 03:47–04:22; US dinner 04:50–05:50; Sharky's dinner
05:36–06:22. Per-capture detail in WORKER3-STATE.md.

## Mix vs Zain's targets (40% busy / 30% empty / 20% closed / 10% street)
- BUSY 79.5% — over target (dinner/lunch rushes delivered; all 7 streams
  are outdoor patios, so busy dominates).
- STREET-OUTDOOR 20.5% — over the ~10% target (all my streams are patios).
- EMPTY HALL 0% — my streams have no indoor halls; worker 1's Davao
  indoor venues + datasets cover EMPTY pool-wide.
- CLOSED 0% — HONEST ZERO. Checked pre-opening at all 5 US venues
  (10:26 EST: chairs placed normally) + Nepal early morning (06:51 NPT:
  chairs placed normally). None of my 7 venues stacks chairs upside-down
  on camera. Worker 1 also 0 (Marunuma chairs down all night; the 16 Nov
  chairs-up sighting was a brief 15:00–17:00 JST window, after deadline).
  CLOSED needs a follow-up capture or a European café — it cannot be
  filled from these venues.

## Discovery summary
40+ candidates eye-checked across ~30 queries, 3 rounds. 7 good streams
claimed (above). **NO good Middle East / Europe YouTube live restaurant
table-cams exist** — only sea/street/beach/view cams (30+ rejected, listed
in WORKER3-STATE.md). US Florida Keys/Gulf patios dominate the usable pool.
Two non-YouTube finds noted (Tokyo Diner London webcamtaxi embed, Encore
Lakeside Grill MO on Twitch) — not capturable with capture_long.sh.

## Failures / incidents (all in WORKER3-STATE.md)
- **VM sandbox write-block 17:12–18:25 PKT Wed** (read-taint EPERM) — fixed
  by VM redeploy; no captures lost (fell in the afternoon gap).
- **Schooner happy-hour FAILED** (01:50 PKT): primary ID NOT LIVE;
  duplicate JIh1MNeIT6E capture stalls at exactly 1.5 MB twice (ffmpeg HLS
  writes initial buffer then stops; single-frame grabs work). Abandoned;
  lunch+dinner busy frames suffice. Dinner via primary worked fine.
- **Sharky's lunch_b SIGTERM at 28.2 min** (20.15 min kept, manifest by
  hand); **Snook's lunch_b HLS demux error at 6.34 min** (replaced by
  lunch_c 24 min); **Snook's dinner_b SIGTERM at 13.34 min** (manifest by
  hand); **Beach Bar lunch SIGTERM at 25.5 min** (25.00 min kept).
- **Disk quota EDQUOT 05:36 PKT:** Sharky's dinner_a attempt 1 died at
  185s ("Disk quota exceeded") when disk hit the ~105 GB btrfs trip point;
  retry succeeded after usage dropped. No data lost.
- **Elbo dinner SKIPPED** (empty patio at 18:48 EST; slot redirected to
  Snook's dinner_b per Zain's busy-first rule).
- Background-exec SIGTERM reaper (~26–32 min, sometimes as early as 3 min)
  killed 2 captures + several alarms; all recovered via re-launch or
  hand-written manifests. /tmp wiped 4+ times by restarts (scratch only).
- Schooner primary ID tBP1K0VbN6U is FLAKY (no manifest URL at 20:26,
  01:47, 02:12; worked 22:00 + 04:50) — duplicate JIh1MNeIT6E is the same
  camera but its HLS stalls in capture_long.sh.

## Distant-table density (for merge weighting)
Snook's HIGHEST (15–20 tables/frame, far tables ~30–60 px wide, 2 lighting
states: rainy grey day + night-lit) · Sharky's HIGH (10–12, elevated, day
+ evening + night) · Schooner / Beach Bar / Nepal MEDIUM · Elbo / Hogs
LOWER (close views). Snook's + Sharky's = 159 frames of the 660, all with
many small/distant tables — the core signal for the 2% → 20–30% recall goal.
