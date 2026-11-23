# Datasets worker (replacement) — STATE
Updated: 2026-11-18 ~11:50 PKT. Deadline: Thu 19 Nov ~09:00 PKT, report by 09:30.
Interim STATUS-datasets.md due ~18:30 PKT today.

## Verified inherited (10 datasets, all PASS eye-check 2 imgs each, CC BY 4.0)
athas-meja-occupancy 1897 imgs 66M; cafeteria-labelling 135 / 11M (person-only);
hotel-common-areas-restaurant 1463 / 278M (polished hotel photos, many non-TS1
classes — filter at merge); insper-restaurant-tables 105 / 7.3M (CCTV, best domain);
jazzel-detect-seats 452 / 45M (CCTV, Tapo cam overlay); littos-seat-detection 509 / 16M;
louis-table-tissue 325 / 23M; namak-mandi-dining 300 / 39M (CCTV); 
saurabh-canteen-occupancy 47 / 2.1M; shi-so-canteen 846 / 59M.
Total inherited: 6,079 imgs, ~0.76 GB. All have .clean-report.json + README.md.

## Empty/interrupted (previous worker) — RESOLVED
- dag-seating: source FOUND = dag-pfpbm/seating-vk0yg — REJECTED (thumbnail is a
  SWIMMING POOL, classes 'a'/'seat'). Empty dir deleted.
- foodcub-table-occupancy: source FOUND = student-project-lab.../table-occupancy-foodcub-3j81s
  v1, CC BY 4.0, 406 imgs — DOWNLOADED + eye-checked 4/4: CLASSROOM, not food court
  (thumbnail misled). REJECTED + deleted 11:50 PKT.
- occupancy-seating: zip truncated (241MB, 170 imgs, NO jsons). Project slug
  my-first-project-pf7gf v18, workspace UNKNOWN — 15+ Universe search queries +
  web search, NOT FOUND. Salvaged the 170 complete images and eye-checked 4/4:
  UNIVERSITY LIBRARY study space, NOT restaurant. REJECTED + deleted (zip + salvaged).

## Accepted NEW (cleaned, README.md + clean-report written)
- chaitanya-occupancy: 268 imgs, 3,375 boxes (Vacant 1913, Occupied 1462), 14M.
  Restaurant CCTV, 2 cams. Default dedup (label-variants pass kept 2775 — too lax).
- headgear-restaurant-tables: 1,156 imgs, 2,233 Table boxes, 82M. Mixed web+CCTV.
- kesiana-table: 199 imgs, 383 Table boxes, 5.8M. Generic table-in-scene photos.
- abhirams-table-occupancy: 60 imgs, 1,255 boxes (Person 677, Table 578), 3.3M.
  Restaurant CCTV; 708 blur-augmented smears removed (Laplacian var<200) + 1068 dupes.
- varun-table-detection: 1,283 imgs, 7,871 boxes (unoccupied-clean 3915, occupied 2867,
  unoccupied-dirty 1089), 90M. Overhead cafeteria CCTV + night-vision.
- zd5q8-restaurant: 128 imgs, 2,398 boxes (customer 1707, waiter 239, dish 452), 8.6M.
  Real restaurant CCTV, several cameras. customer+waiter -> person; dish dropped at merge.
- testmlher-restaurant: 853 imgs, 14,779 boxes (Customer 13573, Staff 1206), 108M.
  Real cafe CCTV (fisheye, 1 camera). Customer+Staff -> person. White face-blur rectangles on some frames.
- riricva-canteen: 59 imgs, 3,623 boxes (tables 2112, empty tables 1511), 6.5M.
  Overhead canteen atrium, distant small tables (run-4 failure mode). Rotated aug copies.
- jade-dining-tables: 105 imgs, 122 Dining-Tables boxes, 3.8M. HOME dining rooms
  (2005-2009 photos) — generic table data. NOTE: blur check removed 77 (threshold
  calibrated on CCTV may be too aggressive for soft old photos — kept 105 sharpest).
- cctv-coffee-shop: 164 imgs, 2,336 boxes (chair 1733, dining table 603), 13M.
  Real modern cafes; heavy noise+cutout augmentation (kept, noted in README).
- hawker-standing: 254 imgs, 2,970 standing-people boxes, 84M. Real hawker-centre
  CCTV (Tiong Bahru). ⚠️ ONLY standing people annotated — seated diners NOT boxed.
  Do NOT merge into general person class; use for teacher re-labeling or standing-only.
- datasetvision-restaurant: 270 imgs, 3,004 boxes (customer 1238, staff 239, table 499,
  chair 1028), 19M. Mix of real restaurant CCTV + polished web photos; the ONLY dataset
  with all 4 TS1 classes dense. 1 watermarked image removed.
- restarant-restaurant: 282 imgs, 6,793 boxes (person 4990, food 1803), 28M.
  Real restaurant CCTV (booths). person -> person; food dropped at merge.
- mudassir-table-detection: 13 imgs, 161 boxes (empty_table 103, occupied_table 58),
  2.1M. Real restaurant CCTV, 2 venues. Tiny but exact TS1 task classes.
- vijay-seat-detection: 100 imgs, 1,022 boxes (empty 828, occupied_seat 194), 7.9M.
  Real eatery CCTV (Philippines BBQ eatery), 1 camera.
- sua-seat-detection: 337 imgs, 399 seat boxes, 14M. Real cafe/lounge photos.
  ⚠️ Sparse annotation (~1.2 boxes/image) — supplementary use only.
- xthza-restaurant-model: 10 imgs, 161 boxes (person 81, mesa 42, mesa_limpia 34,
  mesa_sucia 4), 0.6M. Real restaurant CCTV, 2 cameras. Tiny but exact task classes.
- sfu-bqterrace: 13 imgs, 257 boxes (person 133, chair 69, umbrella 26,
  dining_table 20, bicycle 9), 1.3M. SFU-HW-Objects-v1 (CC BY 4.0) — outdoor
  riverside cafe terrace, HEVC BQTerrace sequence. Sampled every 10th frame;
  dropped frames 190+ (camera pans to highway). Box alignment verified by drawing.
  Other SFU sequences checked: Cactus/ParkScene/Kimono/BQMall — not restaurant.

## CORRECTED TOTALS (recomputed from clean-reports 12:35 PKT 18 Nov — earlier
## running totals had ~118 images of arithmetic drift)
- 27 datasets accepted (10 inherited + 17 new), 11,620 images after cleaning, ~1.1 GB.
- New this session: 5,541 images (11,620 − 6,079 inherited), ~0.3 GB.

## FINAL TOTALS (13:00 PKT 18 Nov, after cross-dedup + sfu-bqterrace)
- 28 datasets, 11,382 images, 112,574 boxes, 1.03 GB. All CC BY 4.0.
- New this session: 18 datasets, 5,303 images (11,382 − 6,079 inherited).

## EXTENDED EYE-CHECK QA PASS (18 Nov ~13:30 PKT)
- 8 extra random samples each from hotel-common-areas, headgear,
  datasetvision, athas (32 total) hunting for hidden watermarks/junk.
- FOUND + REMOVED 4 images: hotel `feat-talking-space` (visible
  "THE ARCHITECT'S DIARY.com" + "TALKING SPACES" watermarks), hotel
  `istockphoto-1343182422` (iStock origin), headgear 2x augmented copies of
  the same iStock photo. Filename sweep for stock-site tokens across ALL
  datasets found no further candidates.
- Everything else passed (one faint "INTERIOR DESIGN" magazine credit in
  headgear + one "KAY" photographer credit in hotel — kept, publication
  credits, not stock watermarks).
- FINAL TOTALS after QA: 28 datasets, 11,378 images, 112,540 boxes, 1.03 GB.

## Batch 5 (18 Nov ~13:00 PKT — from "restaurant" p2 + "table detection" p1)
- restsurv-restaurant-surveillance: 43 imgs, 740 human boxes, 3.9M. Same public
  webcams as datasetvision (beach bar, Tokyo Diner, Elbo Room) — 57/100 frames
  duplicated datasetvision's and were removed; 43 kept are different moments.
- vaiddoorya-restaurant-monitoring (299, exact TS1 classes) — UNAVAILABLE: API
  404s on both project + export (deleted or made private after indexing).
- Rejected at thumbnail: utech-susnq/restaurant-detection (123) — DREAMSTIME
  WATERMARK visible in thumbnail; mohit-imh1b/table-detection-jhe4u (2079) —
  document tables; tables-hvzi0 (225) — office desks; yolo-truv5 (216) —
  magazine cover (warehouse); f1-vision-dwqew (190) — document tables.
- insper-erh3j/restaurant-tables-ymr9k = INHERITED insper-restaurant-tables
  (v4, already owned; project now lists 1544 imgs but latest version is still v4).

## FINAL TOTALS (13:01 PKT 18 Nov, after batch 5)
- 29 datasets, 11,421 images, 113,280 boxes, 1.04 GB. All CC BY 4.0.
- New this session: 19 datasets, 5,342 images (11,421 − 6,079 inherited).

## BOX-QUALITY QA (18 Nov ~13:05 PKT)
- Drew boxes on samples to verify annotation quality:
  - varun: tight table boxes, all tables boxed. GOOD.
  - testmlher: Customer boxes are full-person (median aspect 1.37); small
    because the fisheye cafe is wide/distant. White face-blur rectangles sit
    INSIDE the person boxes (anonymization). GOOD.
  - chaitanya: tight Occupied/Vacant table boxes. GOOD.
  - jade: 3/3 boxes tight around dining tables (one upside-down aug, box
    correctly flipped). GOOD. (One image has a "Palais Royale" store credit
    at the bottom — kept, same bar as other publication credits.)
  - kesiana: 2/5 box-checked images WRONG — a camera riser boxed as "Table",
    and a 4-box image with 2 boxes on torsos/empty space. POOR.
- kesiana-table REMOVED (199 imgs, 383 boxes) — annotation quality too poor
  for a supplementary dataset; loss is 1.7% of the pool.
- sua/littos/louis QA samples (6 each): all pass; sua's sparse flag stands.

## FINAL TOTALS (13:05 PKT 18 Nov, after kesiana removal)
- 28 datasets, 11,222 images, 112,897 boxes, 1.03 GB. All CC BY 4.0.
- New this session: 18 datasets, 5,143 images (11,222 − 6,079 inherited).

## CROSS-DATASET DEDUP (18 Nov ~13:00 PKT)
- Ran cross_dedup_check.py over all 11,620 images: 1 exact + 253 near pairs
  (Hamming <= 2) across 6 datasets. Biggest: headgear<->hotel 244 pairs (same
  web-photo pool); insper<->varun 7 pairs (same CCTV footage); cafeteria<->dv 2;
  dv<->hotel 1. Full pairs in cross-dataset-dups.resolved.json.
- Resolved with resolve_cross_dups.py (keep the richer annotation per shared
  image): removed 251 distinct images — headgear 237, hotel 7, varun 4,
  cafeteria-labelling 2, datasetvision 1. Clean-reports + READMEs updated.
- NEW GRAND TOTAL: 11,369 images, ~1.05 GB.
- Verification re-run of cross_dedup_check.py after resolution: DONE 13:10 PKT —
  11,369 images, 0 exact pairs, 0 near pairs. CLEAN.

## Batch 3 COMPLETE (07:28 UTC 18 Nov)
- Accepted: mudassir, vijay, sua (3). Rejected: aso-tables (COCO subset —
  filenames are COCO IDs, photos are COCO val2017), dining-room-smcna (home
  interiors, mostly decor classes, many images with no table/chair at all).

## Batch 4 COMPLETE (07:31 UTC 18 Nov)
- Accepted: xthza-restaurant-model (10 imgs).
- Rejected: pranav-tables (450) — ALL images 96x96 px thumbnails, useless for
  detection training; studies-clean-messy-table (29) — 2/4 samples single-table
  product shots on white + broken class balance (31 Clean : 1 Messy).
- studies download FAILED once (transient IncompleteRead) — retried OK manually.

## Roboflow Universe — EXHAUSTED (18 Nov ~12:30 PKT)
- ~30 query angles searched (restaurant/cafe/canteen/hawker/dining/seat/chair/
  table/occupancy/diner/bistro/pizzeria/fast food/buffet/eatery/food stall/
  restaurant CCTV + pages 2-3 of major queries). No further candidates found.
- Remaining avenues: Kaggle (new terms), Hugging Face (new terms), GitHub search,
  Open Images V7 (needs Zain's CC BY 2.0 approval — FLAGGED, not downloaded).

## Batch 2 COMPLETE (07:25 UTC 18 Nov)
- 15/15 attempted. 2 transient download failures (furniture-rooms RemoteDisconnected,
  restarant-restaurant IncompleteRead) — BOTH retried OK manually.
- Accepted from batch 2: varun, zd5q8, testmlher, riricva, jade, cctv-coffee-shop,
  hawker-standing, datasetvision-restaurant, restarant-restaurant (9).
- Rejected from batch 2: busy-empty-seats, irish-restaurant, aaa-chair-person,
  teste-person-chair, vic-9classes, mbstakehome-chair-occupancy, furniture-rooms (7).
  Wait — that's 9+7=16; batch 2 had 15 items + varun was pre-restart. Count: batch 2
  list = busy-empty, irish, zd5q8, testmlher, riricva, jade, cctv, hawker, aaa, teste,
  datasetvision, vic, furniture, mbstakehome, restarant (15). Accepted 8 of these 15
  (zd5q8, testmlher, riricva, jade, cctv, hawker, datasetvision, restarant);
  rejected 7. Varun was batch-2 #1, done before the restart.

## PROCESS LESSON (2026-11-18, jade)
- remove_blurred.py threshold 200 was calibrated on abhirams CCTV. For soft old
  photos (jade) it removes too much. For remaining AUGMENTED datasets, check the
  sharpness distribution + eye-check boundary samples BEFORE running it.

## REJECTED after download + eye-check (new)
- foodcub-table-occupancy (406) — classroom, not food court
- nazarbayev-tables (294) — single-table product/catalog shots, one watermarked vudn.com
- iiser-occupancy-estimation (924, MIT) — THERMAL heatmap images, not photos
- occupancy-seating salvaged (170) — university library, not restaurant
- busy-empty-seats (4,396) — 5/8 samples non-restaurant (beach, office, design studio,
  construction site, hallway); generic Flickr scrape, license provenance doubtful
- irish-restaurant (100) — annotations far too sparse (100 boxes/100 imgs; only 20
  table/chair/stool boxes; most visible furniture unannotated) + stock-photo filenames
- aaa-chair-person (867) — non-restaurant CCTV (street entrance, office visitor room,
  admin lab); generic chair/person dataset from random locations
- teste-person-chair (400) — random grab-bag: magazine-cover illustration, religious
  icon painting, stage performance photo, kitchen showroom. Not restaurant at all;
  thumbnail (banquet hall) misled.
- vic-9classes (3,738) — generic indoor objects (home kitchen, office, home dining,
  door close-up); sparse annotations (1.5 boxes/image). Not restaurant.
- mbstakehome-chair-occupancy (34) — Marina Bay Sands infinity POOL photos; pool
  lounge chairs, not restaurant chairs.
- furniture-rooms (1,121) — generic furniture (living rooms, vase product shot,
  workshop tables); only 1/4 samples restaurant.

## Batch 2 downloads (RESTARTED after runtime restart ~06:58 UTC 18 Nov)
- Scripts + logs now live in WORKSPACE (~/workspace/restaurant-ai/run5-data/download_batch2.sh,
  download_batch3.sh) — /tmp was wiped by the restart (helpers + eye-check thumbs lost;
  workspace files all survived). Downloads stage to .download-stage/ and move the zip
  into the dataset dir only on success, so a partial zip never looks complete.
- varun-table-detection DONE 06:48 UTC (before restart) — ACCEPTED: 1,283 imgs, 7,871 boxes
  (unoccupied-clean 3915, occupied 2867, unoccupied-dirty 1089), 90M. Overhead
  cafeteria CCTV + night-vision. README + clean-report written.
- busy-empty-seats v8 (4396) — was 212MB downloaded when restart hit; partial zip deleted,
  RESTARTED 06:58 UTC into staging dir.
- queued: irish-restaurant v1; zd5q8-restaurant v14; testmlher-restaurant v3;
  riricva-canteen v1; jade-dining-tables v2; cctv-coffee-shop v5; hawker-standing v3;
  aaa-chair-person v2; teste-person-chair v1; datasetvision-restaurant v1;
  vic-9classes v19; furniture-rooms v1; mbstakehome-chair-occupancy v2;
  restarant-restaurant v2.
  NOTE: empty dirs irish-restaurant + zd5q8-restaurant appeared at 06:58 (restart minute,
  cause unknown — possibly the dying script advanced past busy-empty); harmless, script reuses them.

## Batch 3 queue (~/workspace/restaurant-ai/run5-data/download_batch3.sh — start AFTER batch 2 finishes)
1. aso-tables — aso-msljs/tables-svu8g v1 (1000, CC BY 4.0, chair/person/dining table).
   THUMBNAIL = pizza close-up (warning) — eye-check after download.
2. mudassir-table-detection — mudassirs-workspace-kenwy/restaurant-table-detection-cvbm0 v2
   (62, CC BY 4.0, empty_table/occupied_table). Thumb: real restaurant CCTV.
3. vijay-seat-detection — vijays-workspace-k0urs/seat-detection-u8zdc v6 (248, CC BY 4.0,
   empty/occupied_seat). Thumb: real eatery CCTV.
4. sua-seat-detection — sua-pqhrg/seat-detection-txp2l v1 (337, CC BY 4.0, seat).
   Thumb: modern cafe lounge.
5. dining-room-smcna — object-detection-smcna/dining-room-5o6ks v3 (91, CC BY 4.0,
   Chair + many indoor classes). Thumb: home dining room — generic, low priority.

## Rejected at thumbnail stage (new, this session)
- seat-detection/seat-detection-2zzxf (2,975) — single chair product shot on white
- omids-workspace/seat-detection-3oldt (974) — single chair product shot on white
- shivrajs-workspace-nwmjg/chair-table-project (95) — product shot WITH watermark
- detr-5eyfv/chair-table-clusters (62) — floor plans, not photos
- scv-vifug/restaurant-i4sqn + restaurant-al9qg (3904/3430) — food classes only
- national-tsing-hua-unversity-jydfj/restaurant (422) — single 'restaurant' scene class
- cafe-si-cafe/cafe-cafe, cafe-nxix8/cafe-ssdbj, a16/cafe-u9cc4, a17nov/cafe-jient —
  junk classes ('f','h','hd')
- sungsik-han-y8tzf/cafe-jwnxb (7405) — coffee-cup classes, junk metadata
- visto/church-seating (69) — church, not restaurant
- sudhanshus-workspace-mjpjl/canteen-tbjlh (5649), pavitra-adaragi/canteen-* — food-waste classes
- sport-equipment/canteen-jgrog, finalprojectai-gi3oq/canteen-mdhp2, fyp-xbreo/canteen-eutnd — food classes only
- balls-lofma/canteen-dwmpn (440) — ball/book/bottle classes
- tes-ixixy/room-occupancy-jueze (2736) — person-only, generic room
- latifa-sassi-gc2rt/room-occupancy-4wqfr (2956) — warehouse (forklift)
- elective-3/library-occupancy (448) — library, not restaurant
- mohameds-workspace-lmgyc/classroom-occupancy-qpviz (360) — classroom
- flower-xyupd/couch-dining-table (15,226) — COCO subset (couch/dining table), COCO already owned
- samuel-messias-jlp0e/table-aqjlz (148) — single desk product shot on white
- student-nk6wt/table-pvt3e (424) — single table product shot
- instancesegmentation-nc2gl/dining-table-coco (200) + try-svjsa/coco-dining-table (501) — COCO-derived
- school-8oi89/table-e2fpw (920) — school workspace, classroom desks likely (thumbnail not fetched)
- 2024summer-placement/occupancy-detection-en5z8 (550) — Inside/Outside, unclear domain
- occupacy-detection/occupancy-detection-eofhk (50) — tiny generic VOC subset
- test-c7ms3/restaurant-e5iym (280) — burger close-up thumbnail (food, not tables)
- week7objectdetection/tables-cch8o (46) — office/common-room lounge, not restaurant
- maskt/tables-vaylk (38) — black/corrupt thumbnail, unverifiable
- new-workspace-ny81x/tables-qguba (122) — document tables
- test-mvijs/tables-gzfhd (90) — table TENNIS
- totalenergies/tables-jtrbz (1,519) — document tables
- mutikedzi/chair-detector-hdzif (1,063) — single wooden chair shot
- chairs-f3tal/sdgp-chair (644) — gaming chair product shot on white
- objectdetection-ttofm/chair-detection-9nnvp (1,414) — office chair in workshop
- data10k/data10k (711) — person against white wall (pose dataset), not restaurant
- aston-hackathon/pascal-rmzeo (8,257) — Pascal VOC; mixed Flickr licenses,
  mostly non-restaurant (license provenance unclear)
- yolo-6y5cv/chair-scratches (109) — BY-NC-SA 4.0 (not in allowed list)
- sebnae/IndoorCrowd (HF, 9,913 frames) — non-commercial research-only license
  + campus (not restaurant) + gated access

## Unavailable — no exportable versions (new)
- fyp-sibxz/tables-aai7z (97) — versions: 0 (thumbnail looked good: dining hall)
- hotel-common-areas-main/restaurant-w7qfp = INHERITED hotel-common-areas-restaurant (v17) — already owned
- littos-workspace/seat-detection-mazum = INHERITED littos-seat-detection — already owned
- saurabh-khegg/canteen-aruv9 = INHERITED saurabh-canteen-occupancy (v3) — already owned

## Batch 2 (to download after batch 1; all CC BY 4.0, thumbs checked unless noted)
- irish-restaurant: 2024-2ndsem-irish-leann-mediamar-3a/restaurant-djom9 v1 (100)
- zd5q8-restaurant: restaurant-zd5q8/restaurant-hluy9 v14 (297)
- testmlher-restaurant: test-mlher/restaurant-xdxm2 v3 (1855 aug)
- riricva-canteen: riricva/canteen-9xwww v1 (62 aug)
- jade-dining-tables: jade-arwen/dining-tables v2 (182 aug)
- cctv-coffee-shop: cctv-jv9xz/coffee-shop-location-decision-e32i0 v5 (209 aug) [no thumb]
- hawker-standing: hawker/hawker-etfy5 v3 (1221) [no thumb; junky class names]

## Batch 3 (to download after batch 2; all CC BY 4.0, thumbs checked unless noted)
- aaa-chair-person: aaa-wst3z/chair-person-b2kg8 v2 (867, no aug) [conference room — MAYBE, eye-check after dl]
- teste-person-chair: teste-gxtgx/person-chair v1 (400, no aug) [banquet hall]
- datasetvision-restaurant: datasetvision/restaurant-inference v1 (382 aug)

## REJECTED at thumbnail stage (Roboflow)
- hello-world-vdryo/seat-zmpnl (8688) — product shots, single red chair on white
- ng-yong-kim-2o55q/tables-ard1z (2928) — product shots, single desk on white
- sensiable/occupancy-4bpwh (9174) — outdoor street/awning, non-restaurant
- assistive-devices/chair-detection-y06j5 (1515) — single chair shots, workshop
- oldfence/smart-store-seating-an4ok (274) — miniature/diorama scene
- aifull/table-person (662) — product shot, single table on white
- yoloworkspace-rhsrl/chair-occupied (259) — SHUTTERSTOCK WATERMARK visible
- chokoppang/occupancy-88ek7 (59) — classroom
- elective-3/occupancy-detection (134) — living room sofa
- dat-nguyentien/chair-table (340) — office/classroom
- multi-object/multi-object-detection-bvbf1 (770) — stock-photo business people
- dinda-zl2gm/meja-ulnm9 (1000) — product shot office desk
- meja-6rwgi/meja-dslw4 (997) — single table product-style shot
- universitas-muhammadiyah-sorong/kursi-p5amc (149) — TOY chairs w/ stick figures
- status-kursi/kursi-bcxsi (35) — classroom
- roboflow-infocomm-project/tray-detection-for-hawker-centres (130) — close-up trays only
- cctv-jv9xz/cafe-wsg7b (48) — staged single chair+table
- dag-pfpbm/seating-vk0yg (360) — swimming pool (see above)

## REJECTED — Kaggle (license)
- itbert/cafe-table-occupancy (489MB) — license UNKNOWN
- todokaggle/restaurant-table-detection (9.5MB) — license UNKNOWN
- thepbordin/indoor-object-detection (384MB) — LGPL-3.0 (not in allowed list) + doors domain

## UNAVAILABLE — no exportable versions (Roboflow)
elipgo-ai/tables-ngkag (2026), vikas-sai/cafe-0mymf (600), traininnoinsight/table-uiadj (1025),
suruchi-arora-s-workspace/dining-table-mf9cu (500), kursi/kursi-81vec (991),
myworld-lzkqd/restaurant-t8oe0 (1456)

## LICENSE-RULE FLAG (for parent/Zain, NOT downloaded)
- Open Images V7 Table subset (~10-15k imgs, ~3-5GB): annotations CC BY 4.0 but
  IMAGES CC BY 2.0 — CC BY 2.0 is not in the task's allowed-license list, so NOT
  downloaded. If Zain approves CC BY 2.0, this is the biggest remaining lever.

## Tools / notes
- Universe search API works via connector surrogate: /universe/search?q=... (12/page,
  page_size ignored). Script: /tmp/rf_search.py "query" [page]. Thumbs: /tmp/rf_thumb.py.
- Thumb check via source.roboflow.com URLs from search results (urllib).
- Clean: python3 ~/workspace/restaurant-ai/run5-data/clean_dataset.py <dir>
- README.md format: copy athas-meja-occupancy/README.md structure.
- Disk: 52GB free at 11:30. Stop if < 15GB.

## FINAL UPDATE — Wed 2026-11-18 13:06 PKT (search exhausted)
- FINAL TOTALS: 28 datasets, 11,222 images, 112,897 boxes, 1.03 GB, all CC BY 4.0.
  (kesiana-table removed 13:05 PKT for poor box quality — 199 imgs deleted.)
- STATUS-datasets.md written 13:06 PKT (ahead of the 18:30 deadline; numbers
  final unless the evening re-search finds a new upload).
- OID plan written to OID-PLAN.md: V7 Table subset measured ~25,500 imgs / ~5 GB
  (from V5 val bbox CSV: Table 593 imgs/val x41.9). V7 bbox CSV URLs 403 from
  this VM (wrong names or not public); V5 val CSV downloads fine. MIDs:
  Table /m/04bcr3, Chair /m/01mzpv, Person /m/01g317,
  Kitchen&dining table /m/0h8n5zk. Still BLOCKED on CC BY 2.0 approval.
- Extra searches 13:06 PKT (all dead ends):
  - "people sitting": pose/action datasets (sitting/standing classes), not restaurant.
  - "eating": eating-qazlv = driver eating while driving (REJECT);
    eating-phues = convenience store CCTV (REJECT, not restaurant);
    eating-50gih = no thumbnail, action classes (skip).
  - "cafe CCTV": all previously seen/rejected (junk classes, coffee-leaf diseases).
- /tmp wiped AGAIN ~13:06 PKT (tmp reaper or restart) — /tmp/ts1-eye recreated.
  Workspace files intact. All scripts/logs live in run5-data/ (survive restarts).
- REMAINING: evening re-search for new Roboflow uploads (low expected value),
  then final report by ~09:30 PKT Thu 2026-11-19.
