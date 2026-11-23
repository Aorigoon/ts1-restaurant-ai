# TS1 run-5 — Public Datasets: Interim Status (Worker 2)

**Current as of Wed 2026-11-18, 13:06 PKT.** Search is exhausted across all
sources (see below); numbers below are final unless the evening re-search
finds a newly uploaded project.

## Totals
- **28 datasets accepted, 11,222 images, 112,897 boxes, 1.01 GB** (all CC BY 4.0)
- Inherited + verified (previous worker): 10 datasets, 6,079 images, ~0.76 GB
- New this session: 18 datasets, 5,143 images, ~0.27 GB
- Location: `~/workspace/restaurant-ai/run5-data/datasets/<name>/`
  (each with README.md + `<name>.clean-report.json`)
- Full per-dataset table: `dataset-stats.json` / `dataset-stats.md` in run5-data/

## Accepted datasets (images after cleaning)
| Dataset | Images | Boxes | MB | Content |
|---|---|---|---|---|
| athas-meja-occupancy | 1,897 | 14,467 | 65 | Indonesian cafe CCTV, table occupancy (3 classes) |
| hotel-common-areas-restaurant | 1,454 | 21,839 | 286 | Hotel/restaurant web photos, 12 furniture classes |
| varun-table-detection | 1,279 | 7,844 | 91 | Overhead cafeteria CCTV + night-vision, occupancy |
| headgear-restaurant-tables | 917 | 1,713 | 64 | Mixed restaurant web photos + CCTV, Table only |
| testmlher-restaurant | 853 | 14,779 | 111 | Cafe CCTV (fisheye), Customer/Staff -> person |
| shi-so-canteen | 846 | 3,920 | 60 | Singapore hawker centre, distant tables |
| littos-seat-detection | 509 | 513 | 15 | Canteen phone photos, Empty/Occupied seats |
| jazzel-detect-seats | 452 | 11,977 | 45 | CCTV, kursi/meja/orang (chair/table/person) |
| sua-seat-detection | 337 | 399 | 13 | Cafe/lounge photos, seat (sparse annotation) |
| louis-table-tissue | 325 | 1,460 | 23 | Restaurant, Empty/Occupied tables |
| namak-mandi-dining | 300 | 2,396 | 39 | Restaurant CCTV, occupancy/cleanliness |
| restarant-restaurant | 282 | 6,793 | 28 | Restaurant CCTV booths, person (+food, drop) |
| datasetvision-restaurant | 269 | 2,988 | 19 | CCTV + web photos, ALL 4 TS1 classes dense |
| chaitanya-occupancy | 268 | 3,375 | 13 | Restaurant CCTV, Occupied/Vacant tables |
| hawker-standing | 254 | 2,970 | 87 | Hawker-centre CCTV, standing-people ONLY (see flag) |
| cctv-coffee-shop | 164 | 2,336 | 13 | Modern cafes, chair/dining table (heavy noise aug) |
| cafeteria-labelling | 133 | 969 | 10 | Cafeteria CCTV, Person only |
| zd5q8-restaurant | 128 | 2,398 | 9 | Restaurant CCTV, customer/waiter (+dish, drop) |
| insper-restaurant-tables | 105 | 2,087 | 7 | Restaurant CCTV, table/people (+objects) |
| jade-dining-tables | 105 | 122 | 4 | Home dining rooms (generic table data) |
| vijay-seat-detection | 100 | 1,022 | 8 | Eatery CCTV, empty/occupied seats |
| abhirams-table-occupancy | 60 | 1,255 | 3 | Restaurant CCTV, Person/Table (blur smears removed) |
| riricva-canteen | 59 | 3,623 | 7 | Overhead canteen atrium, distant small tables |
| saurabh-canteen-occupancy | 47 | 333 | 2 | Canteen, vacant/occupied |
| restsurv-restaurant-surveillance | 43 | 740 | 4 | Bar/restaurant webcams, human only |
| mudassir-table-detection | 13 | 161 | 2 | Restaurant CCTV, empty/occupied tables |
| sfu-bqterrace | 13 | 257 | 1 | Outdoor cafe terrace video frames (SFU, CC BY 4.0) |
| xthza-restaurant-model | 10 | 161 | 1 | Restaurant CCTV, mesa/mesa_limpia/mesa_sucia |

(kesiana-table was accepted then REMOVED for poor box quality — see Rejected.
The 28-dataset / 11,222-image totals exclude it.)

## Flags for the merge (read the READMEs)
- **hawker-standing**: ONLY standing people are annotated — seated diners have
  NO boxes. Do NOT merge into the general person class as-is; use for teacher
  re-labelling or standing-person signal only.
- **sua-seat-detection**: sparse annotation (~1.2 boxes/image) — supplementary only.
- **jade-dining-tables / hotel-common-areas**: home/hotel photos, not CCTV —
  table/chair diversity, not core restaurant data.
- **Cross-dataset dedup DONE + verified**: 251 duplicate images removed across
  5 datasets (headgear<->hotel shared 244 web photos; insper<->varun shared 7
  CCTV frames; + cafeteria/datasetvision overlaps). Re-check after resolution:
  0 pairs remain. Details: `cross-dataset-dups.resolved.json`.
- **Watermark sweep DONE**: 4 images removed (1 Architect's Diary watermark,
  3 iStock copies). Filename sweep for stock-site tokens across all datasets:
  no further candidates.

## Rejected (this session, after download + eye-check)
foodcub (classroom), nazarbayev (product shots + watermark), iiser (thermal
heatmaps), occupancy-seating salvaged (library), busy-empty-seats (5/8
non-restaurant: beach/office/studio/construction/hallway), irish-restaurant
(sparse annotations), aaa-chair-person (street/office/lab CCTV),
teste-person-chair (magazine/icon/stage grab-bag), vic-9classes (generic
indoor), mbstakehome (pool loungers), furniture-rooms (generic furniture),
aso-tables (COCO subset), dining-room-smcna (home interiors, decor classes),
pranav-tables (all images 96x96 px), studies-clean-messy-table (product
shots + 31:1 class balance), competition-chair-detection (office chairs),
kesiana-table (poor box quality — riser/torsos boxed as "Table").

## Rejected at thumbnail / unavailable (this session)
~70 projects (full list in WORKER2-STATE.md), incl. utech restaurant-detection
(DREAMSTIME watermark in thumbnail), vaiddoorya restaurant-monitoring
(API 404 — deleted/private), flower-xyupd couch-dining-table (COCO subset),
Pascal VOC (mixed Flickr licenses), IndoorCrowd (non-commercial license),
fyp-sibxz/tables-aai7z + vikas-sai/cafe-0mymf + 6 others (no exportable versions).

## Sources exhausted
- Roboflow Universe: ~40 query angles + pages 2–3 of major queries.
- Kaggle: all relevant terms (tabular/text only, or unknown license).
- Hugging Face: text/NLP + robot manipulation only.
- Web/GitHub: MessyTable (wrong task), TableBank/TNCR (document tables),
  Soto Madura paper dataset (not public), Casa del Cafe thesis (no dataset link).
- SFU-HW-Objects-v1 (CC BY 4.0): BQTerrace acquired (13 frames); other
  sequences checked (Cactus/ParkScene/Kimono/BQMall/PartyScene — not restaurant).

## Biggest remaining lever (needs Zain's decision)
**Open Images V7 Table subset: ~25,500 images, ~5 GB** (measured from the V5
validation bbox CSV: Table 593 imgs/val, extrapolated 41.9x to train).
Annotations are CC BY 4.0 but the IMAGES are CC BY 2.0 — NOT in the allowed
list, so NOT downloaded. Full plan + procedure + caveats: `OID-PLAN.md`.
If Zain approves CC BY 2.0, this nearly doubles the pool and directly targets
distant-table detection.

## Notes
- Runtime restarts hit twice today (~11:27 PKT killed the previous worker;
  ~11:58 PKT wiped /tmp mid-download). All scripts/logs now live in the
  workspace (survive restarts); downloads stage to `.download-stage/` and
  move on success only. No data was lost.
- Disk: 49 GB free (13:06 PKT). This worker's datasets use 1.01 GB.
- Eye-check bar held throughout: 4 random samples per dataset minimum,
  plus box-overlay verification on varun/testmlher/chaitanya/hawker/jade/
  kesiana/sfu-bqterrace, plus a 32-sample extended QA pass on the 4 largest
  web-photo/CCTV datasets.
