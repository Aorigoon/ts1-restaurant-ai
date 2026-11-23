# TS1 Run-5 Class Map

Authoritative per-dataset class mapping for the run-5 merge. train.py uses ONLY 3 classes: **person (COCO 1), chair (COCO 62), dining table (COCO 67)**. Everything else is dropped at merge. Machine-readable version: `classmap-run5.json`.

Built 2026-11-21 from every `_annotations.coco.json` under `datasets/` (28 datasets + OID). Box counts are exact counts from the JSONs, not estimates.

## Verification gate — expected merged counts

| Pool | Images in | Images w/ ≥1 kept box | Boxes in | Boxes kept | person (1) | chair (62) | dining table (67) |
|---|---|---|---|---|---|---|---|
| 28 datasets (excl. hawker-standing) | 10,968 | 10,328 | 109,927 | 99,150 | 29,124 | 24,717 | 45,309 |
| OID V7 | 10,824 | 10,824 | 95,024 | 95,024 | 19,633 | 32,159 | 43,232 |
| **Combined** | **21,792** | **21,152** | **204,951** | **194,174** | **48,757** | **56,876** | **88,541** |

Cross-checks (exact match, no discrepancies):
- 28 datasets incl. hawker-standing: 11,222 images / 112,897 boxes = `dataset-stats.json` totals.
- OID: 10,824 images / 95,024 boxes = OID README totals (train 10,226 / 93,169; validation 598 / 1,855).
- Coverage: every category of every dataset is mapped (script-verified, zero missing/extra keys).

Note on images: 640 images in the 28-dataset pool keep **zero** boxes after mapping (mostly shi-so: 635 images carry only Queuing/Tray/Leftover boxes). The merge kernel should drop images with zero kept boxes, giving **10,328** merged images from the 28 datasets. If the kernel instead keeps empty images, the count is 10,968.

## Excluded datasets

| Dataset | Images | Boxes | Reason |
|---|---|---|---|
| hawker-standing | 254 | 2,970 | Its only class is `standing-people`; boxes cover ONLY standing/walking people while seated diners (the majority) are unannotated (collector verified by drawing boxes on a busy frame). Merging into person would teach "person = standing only" and poison seated-person detection. Frames remain available for teacher re-labelling. |

## Per-dataset mapping

### abhirams-table-occupancy

Images: 60 (→ 60 with ≥1 kept box) · Boxes: 1255 → 1255 kept

| Original category (id) | Boxes | Decision | Reason |
|---|---|---|---|
| `Person` (1) | 677 | person (1) | person |
| `Table` (2) | 578 | dining table (67) | dining table |

### athas-meja-occupancy

Images: 1897 (→ 1897 with ≥1 kept box) · Boxes: 14467 → 14467 kept

| Original category (id) | Boxes | Decision | Reason |
|---|---|---|---|
| `meja_terisi` (3) | 8547 | dining table (67) | Indonesian: meja=table, terisi=occupied -> occupied table |
| `meja_bersih` (1) | 4749 | dining table (67) | Indonesian: meja=table, bersih=clean -> clean table |
| `meja_kotor` (2) | 1171 | dining table (67) | Indonesian: meja=table, kotor=dirty -> dirty table |

### cafeteria-labelling

Images: 133 (→ 133 with ≥1 kept box) · Boxes: 969 → 969 kept

| Original category (id) | Boxes | Decision | Reason |
|---|---|---|---|
| `Person` (1) | 969 | person (1) | person |

### cctv-coffee-shop

Images: 164 (→ 164 with ≥1 kept box) · Boxes: 2336 → 2336 kept

| Original category (id) | Boxes | Decision | Reason |
|---|---|---|---|
| `chair` (1) | 1733 | chair (62) | chair |
| `dining table` (2) | 603 | dining table (67) | dining table |

### chaitanya-occupancy

Images: 268 (→ 268 with ≥1 kept box) · Boxes: 3375 → 3375 kept

| Original category (id) | Boxes | Decision | Reason |
|---|---|---|---|
| `Vacant` (2) | 1913 | dining table (67) | EYE-CHECKED: boxes surround empty TABLES (per-table occupancy, README agrees) |
| `Occupied` (1) | 1462 | dining table (67) | EYE-CHECKED: boxes surround TABLES with diners (per-table occupancy, README agrees) |

### datasetvision-restaurant

Images: 269 (→ 269 with ≥1 kept box) · Boxes: 2988 → 2988 kept

| Original category (id) | Boxes | Decision | Reason |
|---|---|---|---|
| `customer` (2) | 1238 | person (1) | person (diner) |
| `chair` (1) | 1016 | chair (62) | chair |
| `table` (4) | 495 | dining table (67) | dining table |
| `staff` (3) | 239 | person (1) | person (staff) |

### hawker-standing — EXCLUDED

Images: 254 · Boxes: 2970 · EXCLUDE ENTIRELY: its only class is standing-people; boxes cover ONLY standing/walking people while seated diners (the majority) are unannotated (verified by collector by drawing boxes on a busy frame). Merging into person would teach 'person = standing only' and poison seated-person detection. Frames remain available for teacher re-labelling.

### headgear-restaurant-tables

Images: 917 (→ 917 with ≥1 kept box) · Boxes: 1713 → 1713 kept

| Original category (id) | Boxes | Decision | Reason |
|---|---|---|---|
| `Table` (1) | 1713 | dining table (67) | dining table |

### hotel-common-areas-restaurant

Images: 1454 (→ 1450 with ≥1 kept box) · Boxes: 21839 → 17007 kept

| Original category (id) | Boxes | Decision | Reason |
|---|---|---|---|
| `Dining Chairs` (5) | 7508 | chair (62) | chair (dining) |
| `Outdoor Dining Chair` (9) | 3530 | chair (62) | chair (outdoor dining) |
| `Dining Tables` (6) | 3320 | dining table (67) | dining table |
| `Hanging picture frames` (8) | 1805 | DROP | DROP: decor, not person/chair/table |
| `Artificial Plants` (2) | 1426 | DROP | DROP: decor, not person/chair/table |
| `Barstool` (3) | 1276 | chair (62) | chair (bar stool is a seat; eye-checked: tall stools at bar) |
| `Outdoor Dining Table` (10) | 1161 | dining table (67) | dining table (outdoor) |
| `Bench` (4) | 953 | DROP | DROP: long multi-seat banquette/bench rows, not individual chairs; collector's chair-family count excludes Bench (eye-checked) |
| `Table Lamps` (12) | 267 | DROP | DROP: decor, not person/chair/table |
| `Rugs` (11) | 235 | DROP | DROP: decor, not person/chair/table |
| `Accent Chairs` (1) | 212 | chair (62) | chair (armchair-style seat) |
| `End - Side Tables` (7) | 146 | DROP | DROP: small side cabinet/accent table, not a dining table (eye-checked) |

### insper-restaurant-tables

Images: 105 (→ 105 with ≥1 kept box) · Boxes: 2087 → 1430 kept

| Original category (id) | Boxes | Decision | Reason |
|---|---|---|---|
| `table` (25) | 898 | dining table (67) | dining table |
| `people` (19) | 532 | person (1) | person |
| `QR code` (1) | 249 | DROP | DROP: QR code, not person/chair/table |
| `plate of food` (21) | 85 | DROP | DROP: food/tableware, not person/chair/table |
| `mobile` (16) | 80 | DROP | DROP: phone, not person/chair/table |
| `cup` (10) | 47 | DROP | DROP: tableware, not person/chair/table |
| `bowl of food` (8) | 41 | DROP | DROP: food/tableware, not person/chair/table |
| `glass` (12) | 40 | DROP | DROP: tableware, not person/chair/table |
| `bag with straw` (3) | 40 | DROP | DROP: bag, not person/chair/table |
| `bag` (2) | 28 | DROP | DROP: bag, not person/chair/table |
| `spoon` (24) | 19 | DROP | DROP: cutlery, not person/chair/table |
| `chopstick` (9) | 16 | DROP | DROP: cutlery, not person/chair/table |
| `menu` (15) | 4 | DROP | DROP: menu, not person/chair/table |
| `tray of food` (26) | 3 | DROP | DROP: tray/food, not person/chair/table |
| `vase with flower` (27) | 2 | DROP | DROP: decor, not person/chair/table |
| `knife` (14) | 1 | DROP | DROP: cutlery, not person/chair/table |
| `napkin` (17) | 1 | DROP | DROP: tableware, not person/chair/table |
| `bottle` (7) | 1 | DROP | DROP: bottle, not person/chair/table |

### jade-dining-tables

Images: 105 (→ 105 with ≥1 kept box) · Boxes: 122 → 122 kept

| Original category (id) | Boxes | Decision | Reason |
|---|---|---|---|
| `Dining-Tables` (1) | 122 | dining table (67) | dining table (home dining rooms, supplementary diversity) |

### jazzel-detect-seats

Images: 452 (→ 452 with ≥1 kept box) · Boxes: 11977 → 11977 kept

| Original category (id) | Boxes | Decision | Reason |
|---|---|---|---|
| `kursi` (1) | 6183 | chair (62) | Indonesian: kursi=chair |
| `meja` (2) | 2994 | dining table (67) | Indonesian: meja=table |
| `orang` (3) | 2800 | person (1) | Indonesian: orang=person |

### littos-seat-detection

Images: 509 (→ 509 with ≥1 kept box) · Boxes: 513 → 513 kept

| Original category (id) | Boxes | Decision | Reason |
|---|---|---|---|
| `Empty` (1) | 489 | chair (62) | EYE-CHECKED: box surrounds a single empty plastic CHAIR (seat occupancy) |
| `Occupied` (2) | 24 | chair (62) | EYE-CHECKED: occupied seat; box includes the seated occupant (seat occupancy, only 24 boxes) |

### louis-table-tissue

Images: 325 (→ 324 with ≥1 kept box) · Boxes: 1460 → 1459 kept

| Original category (id) | Boxes | Decision | Reason |
|---|---|---|---|
| `Occupied` (2) | 796 | dining table (67) | per-table occupancy (README; Singapore hawker choping concept) |
| `Empty` (1) | 663 | dining table (67) | EYE-CHECKED: box surrounds an empty TABLE setting incl. its chairs (per-table occupancy, README agrees) |
| `Tissue Packet - vdataset louis-vd3t4` (3) | 1 | DROP | DROP: tissue packet marker, not person/chair/table (1 box) |

### mudassir-table-detection

Images: 13 (→ 13 with ≥1 kept box) · Boxes: 161 → 161 kept

| Original category (id) | Boxes | Decision | Reason |
|---|---|---|---|
| `empty_table` (1) | 103 | dining table (67) | empty table |
| `occupied_table` (2) | 58 | dining table (67) | occupied table |

### namak-mandi-dining

Images: 300 (→ 300 with ≥1 kept box) · Boxes: 2396 → 2396 kept

| Original category (id) | Boxes | Decision | Reason |
|---|---|---|---|
| `not_occupied` (3) | 1013 | dining table (67) | EYE-CHECKED: box surrounds an unoccupied TABLE + benches |
| `clean` (1) | 915 | dining table (67) | EYE-CHECKED: box tightly on a clean TABLE surface |
| `not_clean` (2) | 282 | dining table (67) | EYE-CHECKED: box surrounds a dirty TABLE with diners |
| `occupied` (4) | 186 | dining table (67) | EYE-CHECKED: box surrounds an occupied TABLE with diners |

### oid-v7-table

Images: 10824 (→ 10824 with ≥1 kept box) · Boxes: 95024 → 95024 kept

| Original category (id) | Boxes | Decision | Reason |
|---|---|---|---|
| `table` (0) | 43010 | dining table (67) | OID Table class -> dining table |
| `chair` (2) | 32159 | chair (62) | OID Chair class -> chair |
| `person` (3) | 19633 | person (1) | OID Person class -> person |
| `kitchen_dining_table` (1) | 222 | dining table (67) | OID Kitchen & dining room table class -> dining table (NOTE: actual COCO name is 'kitchen_dining_table', not 'kitchen_dining') |

### restarant-restaurant

Images: 282 (→ 282 with ≥1 kept box) · Boxes: 6793 → 4990 kept

| Original category (id) | Boxes | Decision | Reason |
|---|---|---|---|
| `person` (2) | 4990 | person (1) | person |
| `food` (1) | 1803 | DROP | DROP: food, not person/chair/table |

### restsurv-restaurant-surveillance

Images: 43 (→ 43 with ≥1 kept box) · Boxes: 740 → 740 kept

| Original category (id) | Boxes | Decision | Reason |
|---|---|---|---|
| `human` (1) | 740 | person (1) | person |

### riricva-canteen

Images: 59 (→ 59 with ≥1 kept box) · Boxes: 3623 → 3623 kept

| Original category (id) | Boxes | Decision | Reason |
|---|---|---|---|
| `tables` (2) | 2112 | dining table (67) | occupied tables (overhead canteen view) |
| `empty tables` (1) | 1511 | dining table (67) | empty tables (overhead canteen view) |

### saurabh-canteen-occupancy

Images: 47 (→ 47 with ≥1 kept box) · Boxes: 333 → 333 kept

| Original category (id) | Boxes | Decision | Reason |
|---|---|---|---|
| `vacant` (2) | 274 | chair (62) | EYE-CHECKED: boxes surround individual empty CHAIRS (seat occupancy) |
| `occupied` (1) | 59 | chair (62) | EYE-CHECKED: occupied seat; box includes the seated person (seat occupancy) |

### sfu-bqterrace

Images: 13 (→ 13 with ≥1 kept box) · Boxes: 257 → 222 kept

| Original category (id) | Boxes | Decision | Reason |
|---|---|---|---|
| `person` (3) | 133 | person (1) | person |
| `chair` (2) | 69 | chair (62) | chair |
| `umbrella` (4) | 26 | DROP | DROP: umbrella, not person/chair/table |
| `dining_table` (1) | 20 | dining table (67) | dining table |
| `bicycle` (7) | 9 | DROP | DROP: bicycle, not person/chair/table |

### shi-so-canteen

Images: 846 (→ 211 with ≥1 kept box) · Boxes: 3920 → 923 kept

| Original category (id) | Boxes | Decision | Reason |
|---|---|---|---|
| `Queuing` (3) | 1772 | DROP | DROP per run-5 task rule (behavior/state class). FLAG: eye-check confirms Queuing boxes ARE tight person boxes (people in queues) and the dataset README recommends mapping to person; flip to coco_id 1 to gain 1,772 person boxes if the coordinator decides otherwise. |
| `Tray` (4) | 951 | DROP | DROP: tray, not person/chair/table |
| `Empty-Seat` (1) | 923 | chair (62) | empty seat -> chair |
| `Leftover_plate-drink` (2) | 274 | DROP | DROP: leftover plate/drink, not person/chair/table |

### sua-seat-detection

Images: 337 (→ 337 with ≥1 kept box) · Boxes: 399 → 399 kept

| Original category (id) | Boxes | Decision | Reason |
|---|---|---|---|
| `seat` (1) | 399 | chair (62) | seat -> chair |

### testmlher-restaurant

Images: 853 (→ 853 with ≥1 kept box) · Boxes: 14779 → 14779 kept

| Original category (id) | Boxes | Decision | Reason |
|---|---|---|---|
| `Customer` (1) | 13573 | person (1) | person (customer) |
| `Staff` (2) | 1206 | person (1) | person (staff) |

### varun-table-detection

Images: 1279 (→ 1279 with ≥1 kept box) · Boxes: 7844 → 7844 kept

| Original category (id) | Boxes | Decision | Reason |
|---|---|---|---|
| `unoccupied-clean` (2) | 3901 | dining table (67) | EYE-CHECKED: box surrounds an unoccupied clean TABLE (booth) |
| `occupied` (1) | 2856 | dining table (67) | occupied table (per-table occupancy) |
| `unoccupied-dirty` (3) | 1087 | dining table (67) | unoccupied dirty table (per-table occupancy) |

### vijay-seat-detection

Images: 100 (→ 100 with ≥1 kept box) · Boxes: 1022 → 1022 kept

| Original category (id) | Boxes | Decision | Reason |
|---|---|---|---|
| `empty` (1) | 828 | chair (62) | EYE-CHECKED: boxes surround individual empty plastic CHAIRS |
| `occupied_seat` (2) | 194 | chair (62) | EYE-CHECKED: occupied seat; box includes the seated person |

### xthza-restaurant-model

Images: 10 (→ 10 with ≥1 kept box) · Boxes: 161 → 161 kept

| Original category (id) | Boxes | Decision | Reason |
|---|---|---|---|
| `person` (4) | 81 | person (1) | person |
| `mesa` (1) | 42 | dining table (67) | Spanish: mesa=table |
| `mesa_limpia` (2) | 34 | dining table (67) | Spanish: mesa_limpia=clean table |
| `mesa_sucia` (3) | 4 | dining table (67) | Spanish: mesa_sucia=dirty table |

### zd5q8-restaurant

Images: 128 (→ 128 with ≥1 kept box) · Boxes: 2398 → 1946 kept

| Original category (id) | Boxes | Decision | Reason |
|---|---|---|---|
| `customer` (1) | 1707 | person (1) | person (customer) |
| `dish` (2) | 452 | DROP | DROP: dish/food, not person/chair/table |
| `waiter` (3) | 239 | person (1) | person (waiter) |

## Eye-check log (ambiguous semantics resolved by drawing boxes on 2 sample images each)

| Dataset | Classes | Verdict |
|---|---|---|
| chaitanya-occupancy | Occupied / Vacant | TABLE — boxes surround tables (occupied tables w/ diners, empty tables) |
| littos-seat-detection | Empty / Occupied | SEAT/chair — Empty box surrounds a single plastic chair; Occupied box = seated person + chair |
| louis-table-tissue | Empty / Occupied | TABLE — boxes surround table settings incl. chairs (loose boxes) |
| saurabh-canteen-occupancy | vacant / occupied | SEAT/chair — vacant boxes surround individual chairs; occupied box includes the seated person |
| namak-mandi-dining | not_occupied / clean / not_clean / occupied | TABLE — all four box tables (+benches/diners); clean boxes tight on table surface |
| varun-table-detection | unoccupied-clean / occupied / unoccupied-dirty | TABLE — boxes surround booth tables |
| vijay-seat-detection | empty / occupied_seat | SEAT/chair — empty boxes surround individual plastic chairs; occupied_seat includes seated person |
| shi-so-canteen | Queuing / Empty-Seat | Queuing boxes ARE tight person boxes (people in queues) — but DROPPED per task rule; see flag below |
| hotel-common-areas-restaurant | Barstool / Bench / End - Side Tables / Accent Chairs | Barstool = tall stools at bar → chair; Bench = long multi-seat banquette rows → DROP; End-Side Tables = small side cabinet → DROP; Dining Tables/Chairs confirmed |

Unambiguous datasets (name + README agree, no eye-check needed): abhirams, athas (meja=table), cafeteria, cctv-coffee-shop, datasetvision, headgear, insper, jade, jazzel (kursi/meja/orang), mudassir (empty_table/occupied_table), riricva (tables/empty tables), restarant, restsurv (human), sfu-bqterrace, sua (seat), testmlher, xthza (mesa=table), zd5q8, OID.

## Flags for the coordinator

1. **shi-so Queuing (1,772 boxes, 382 images):** DROPPED per the task rule, but the eye-check confirms these are tight, valid person boxes and the dataset README recommends mapping them to person. Flipping the single `Queuing` entry in `classmap-run5.json` to `coco_id: 1` would add 1,772 person boxes and raise shi-so's kept images from 211 to 593. Recommend the coordinator decide explicitly.
2. **OID category name:** the COCO JSONs use `kitchen_dining_table` (222 boxes), not `kitchen_dining` as the brief said. The JSON uses the real name.
3. **hotel-common-areas Bench (953 boxes) + End - Side Tables (146 boxes):** DROPPED as judgment calls (eye-checked: banquette rows / side cabinets). If the coordinator wants benches as chairs, flip `Bench` to 62.
4. **Occupied-seat boxes include the seated person** (littos, saurabh, vijay): the box covers person + chair. Kept as chair (62) — consistent with seat-occupancy semantics, but the merge kernel should know these chair boxes are person-sized, not chair-tight.
5. **Loose table boxes** (louis, namak-mandi): table boxes include surrounding chairs/benches and sometimes diners. Kept as table (67).
6. **Watermark spotted in a kept shi-so image:** one eye-check sample carries a visible "gettyimages / Credit: Bloomberg" watermark. The collector removed 12 Alamy images from this dataset but this Getty one survived — worth a filename/watermark sweep before merge (not part of this mapping task).
7. **hotel-common-areas chair count:** kept chair boxes total 12,526 (Dining Chairs 7,508 + Outdoor Dining Chair 3,530 + Barstool 1,276 + Accent Chairs 212), vs the README's "12,594 chair-family boxes" — the 68-box difference is the 2 watermarked images removed after the README was written. No action needed.
