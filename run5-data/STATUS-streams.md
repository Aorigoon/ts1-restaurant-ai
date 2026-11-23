# Run-5 streams — FINAL status (worker1)

**Written:** Thu 19 Nov 2026, ~03:00 PKT, updated ~05:10 PKT (FINAL — collection + cleaning + tagging done; final report to parent follows)
**Worker:** worker1 (streams/frames below are worker1's only; worker3's streams are separate)

## Totals (worker1, FINAL)

- **Frames delivered: 1,230** (cleaned, deduped, category-tagged) at 1/30s, ~230 MB
- **Frames extracted (raw): 2,603** — cleaning removed 1,373 near-identical duplicates (dhash hamming ≤3 vs previous kept frame, 1 frame kept per 5 min in static runs); **0 dark / 0 blurred / 0 corrupt** frames found
- **Video captured: ~1,301 min (~14.2 GB)** across 7 streams; raw video deleted after frame extraction + verification (frames-first rule — see Quota note)
- **Streams: 7** (4 Davao + 2 Koh Samui + 1 Japan)
- **CLOSED (chairs upside-down): 0 frames** — genuine gap, hunted all night (see below)

## Per-stream (FINAL)

| Stream | Location | URL (video ID) | Windows captured (PKT) | Min | Raw frames | Kept frames | Distant-table density (eye estimate) | Eye-check note |
|---|---|---|---|---|---|---|---|---|
| Lodi's Eatery (inside) | Agdao, Davao City, PH | 7op6k-N2S48 | 10:15–12:20 (lunch), 15:00–17:00 (dinner) | ~207 | 414 | 179 | LOW — 1–2 tables/frame, small, partly occluded | Counter-dominant; good people/chair examples; tables weak |
| Lyn's Sisig Beef BBQ (servery cam) | Davao City, PH | vnniDOWtM3Q | 10:15–12:20, 15:00–17:00, 17:45–18:35 (eve2) | ~258 | 515 | 322 | MEDIUM — 6–8 tables/frame, mid-distance | Best Davao stream: dining area behind servery, people sitting (occupied examples) |
| No Stress Restaurant (beach terrace) | Lamai, Koh Samui, TH | xz0WEWxhHZY | 10:18–12:20, 15:00–17:00, 17:45–18:35 | ~257 | 513 | 115 | MEDIUM — 5–6 tables/frame, mid-distance, outdoor | Mostly EMPTY tables (FREE examples); street/outdoor category |
| Bankerohan Eatery | Davao City, PH | l-XLDB2Jh4Y | 10:20–12:20, 15:00–17:00 | ~209 | 418 | 307 | LOW — 1–2 tables/frame, edge of frame, occluded by counter | Good people examples; tables weak |
| Lyn's Food Haus QUAD VIEW | Bankerohan, Davao City, PH | _9K8wSVX0I8 | 15:00–17:00 (dinner), 17:45–18:35 (eve2), 19:01–19:46 (eve3) | ~182 | 363 | 226 (BL crops) | HIGH in BL quadrant — ~10 tables/frame (outdoor food court), small/distant | BL quadrant cropped to `frames/foodhaus_bl_20261118/` (226 frames); quad originals retained as source-only |
| Banyan Food Market | Koh Samui, TH | _TTK7VxTyCA | 17:45–18:35 (eve2), 19:01–19:46 (eve3) | ~95 | 190 | 53 | HIGHEST — 15–20 tables/frame, wide elevated view, many small/distant, people sitting | Best distant-table stream found all day; evening dinner rush |
| Marunuma Kogen Restaurant | Gunma, Japan | Xd5ssXY_BVA | 17:45–18:35 (eve2), 02:00–02:30 (night), 04:30–04:50 (morning, reboot cut it to ~20 min) | ~95 | 190 | 28 | HIGH count — 40+ tables/frame, many distant; 3 lighting states: evening, dim night (lum 38.7), BRIGHT morning daylight (best quality) | Fresh captures only (excluded-list override per Zain 17:04). Chairs DOWN at every probe — NOT chairs-up. See CLOSED gap. |

Minutes are frame-derived (frames × 30 s) and match capture logs.

## Mix (FINAL, by kept frames — tags in `worker1/tags.json`)

Target: 40% BUSY / 30% EMPTY / 20% CLOSED / 10% STREET-OUTDOOR.

| Category | Frames | % | Streams |
|---|---|---|---|
| BUSY (people sitting) | 1,087 | 88.4% | lodis 179, sisig 322, bankeatery 307, foodhaus BL 226, banyan 53 |
| EMPTY HALL | 28 | 2.3% | marunuma 28 (9 evening + 7 night + 12 bright morning) |
| CLOSED (chairs upside-down) | 0 | 0% | — |
| STREET/OUTDOOR | 115 | 9.3% | nostress 115 |

Why busy dominates: dedupe compresses static empty halls hardest (nostress 513→115, marunuma 150→16) while busy frames survive (people movement breaks dhash). Pre-cleaning raw mix was busy ~74% / empty-ish ~26% (nostress+marunuma 663/2,563). Keeping hundreds of identical empty frames to hit 30% would have been padding with junk — the instructions said not to.

## CLOSED gap (0 frames — hunted, not found)

Probes for chairs-up, all negative:
- Marunuma 21:07 JST Wed: chairs DOWN, hall dark. **05:57 JST Thu (pre-opening): chairs DOWN**, hall set for the day, empty, dim. **08:26 JST Thu: hall BRIGHT (daylight), empty, chairs DOWN** — captured 20 min (best-quality empty distant-table frames, 12 kept).
- Food Haus quad 21:59 + 23:51 PHT Wed: still busy/active. **04:58 PHT Thu: venue OPEN, people eating**, chairs normal.
- Lodi's + Bankeatery 21:43 PHT Wed: still open, chairs normal.
- Banyan 21:00 + 21:45 ICT Wed: still busy (couples dancing at 21:45), no closing.
- Davao/Thailand venues run late / effectively 24h and do not stack chairs on tables.

The 16 Nov Marunuma chairs-up sighting (18:01/18:31 JST) looks like a brief between-services cleaning window (~15:00–17:00 JST = 11:00–13:00 PKT) that falls AFTER the 09:00 Thu deadline — not capturable in this run. **Recommendation:** a follow-up capture in that JST window (or a different venue type — e.g. a European cafe that stacks chairs at closing) is needed for the 20% CLOSED target.

## Cleaning method

- Script: `worker1/clean_frames.py` (PIL+numpy; dhash dedupe, mean-luminance dark check, Laplacian-variance blur check). Thresholds: dark_max 12.0, blur_min 80, dupe hamming ≤3, min-gap 10 frames (1 kept per 5 min in static runs).
- Validation: dupe-pair contact sheet eye-checked 02:35 PKT (kept vs flagged frames 30 s apart are near-identical in all 4 sampled streams); random 14-frame kept-sample sheet eye-checked — no junk (no black/offline/ads).
- Per-stream reports: `frames/<stream>.clean-report.json` (worker3's format).
- Food Haus BL crops: PIL crop (0,360,640,720) of kept quad frames → `frames/foodhaus_bl_20261118/`; one crop eye-checked (outdoor court, ~10 tables, occupied).
- Category tags: `worker1/tags.json` (per-stream + per-prefix kept counts, distant-table density notes).

## Rejected streams (eye-checked, 13 total)

Street views with no/few tables: El Gaucho Samui + Bangkok Soi 11, Ritz Madeira, Balut/Siomai, Majah/Carolina, Henry Africa's, Mallorca Peguera. Counter/kitchen close-ups: Kitchen DIVE Tokyo, Jane Eatery, Food Haus outside cam. Other: Party Area (van yard), Cafe del Mar Ibiza (night sea view).

## Environment problems (Wed 18 → Thu 19 Nov)

- **11 VM reboots** (11:26, 11:57, 13:05, 15:08, 17:44, 19:46, 21:26, ~23:45, ~01:27, ~03:26, ~04:47 PKT) — /tmp wiped, all detached captures killed each time; segments on disk survived; relaunched every time. Monitor script restarted after each.
- **Disk quota (btrfs):** writes failed with EDQUOT/EPERM despite df showing ~50 GB free; trip point ≈105 GB used. Mitigation: frames-first — raw video deleted after extraction. Failures are TRANSIENT (clear in minutes); retries work. Final disk: 47 GB free.
- **eve1 loss (~17:44):** evening round 1 (~10 min × 5 streams) lost — extraction failed on a transient EPERM and cleanup deleted the segments before frame counts were verified. Lesson applied: never delete video before verifying frames. Eve2 re-captured the window.
- **Proxy/TLS flakiness:** simultaneous ffmpeg deaths on all streams twice (15:59, 17:17); yt-dlp -j/-g intermittently fails (Marunuma needed 4 script attempts + manual ffmpeg; Banyan -g failed from ~20:51, could not probe/capture it after eve3).
- **Background exec SIGTERM:** sleeps/captures get SIGTERM at ~20–48 min; detached `setsid nohup` captures survive it but not reboots.

## Key paths

- Frames: `~/workspace/restaurant-ai/run5-data/frames/` (7 stream dirs + `foodhaus_bl_20261118/`)
- Clean reports: `~/workspace/restaurant-ai/run5-data/frames/<stream>.clean-report.json`
- Tags: `~/workspace/restaurant-ai/run5-data/worker1/tags.json`
- Cleaning script: `~/workspace/restaurant-ai/run5-data/worker1/clean_frames.py`
- Log: `~/workspace/restaurant-ai/run5-data/worker1/PLAN.md`
- Claims: `~/workspace/restaurant-ai/run5-data/streams/CLAIMED.md`
