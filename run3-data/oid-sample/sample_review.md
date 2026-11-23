# OID V7 Table-family — 60-image sample review (16 Nov 2026)

**Method:** Random sample (seed 42) of 60 images from the 625 validation-split images
with a non-depiction, non-group Table-family box (Table /m/04bcr3, Kitchen & dining
room table /m/0h8n5zk, Coffee table /m/078n6m; Billiard excluded). Downloaded with
official downloader.py (CVDF), 60/60 OK. Eyeballed on 6 contact sheets (10/sheet).

**Question:** kitni images outdoor/cafe/restaurant jaisi hain (run 3 ka target domain)?

## Tally

| Class | Count | IDs |
|---|---|---|
| OUTDOOR-ish | **8 / 60 = 13.3%** | #4, #11, #12, #19, #28, #34, #50, #56 |
| UNCLEAR | 1 | #5 |
| INDOOR / other | 51 | baqi sab |

**Restaurant/cafe-relevant outdoor (target domain ke qareeb): sirf ~2–3 / 60 (~4%)**
— #4 (street cafe tables, Santas) aur #12 (patio chairs/table) hi target jaisi hain.
Baaki outdoor: picnic table (#19), market stall (#28), card table (#11),
cobblestone stools (#34, borderline), house patio (#50), bowls lawn (#56).

## Per-image classification

| # | ImageID (short) | Verdict | Note |
|---|---|---|---|
| 0 | 024f0e6cc2e7b405 | INDOOR | banquet hall, long dining table |
| 1 | 1083118b7220093e | OTHER | organ/keyboard product shot, white bg |
| 2 | 0a6bc386b28f2aac | INDOOR | hotel bedroom |
| 3 | 0b050a6f79e6b255 | INDOOR | gift table, banquet |
| 4 | 0b83e754be780735 | OUTDOOR | street, Santas at outdoor cafe tables |
| 5 | 10487b082a620b1a | UNCLEAR | B&W stone furniture photos (catalog?) |
| 6 | 10dc68dcca25738 | INDOOR | table-setting close-up |
| 7 | 19154348693be6b6 | INDOOR | round metal table, showroom/workshop |
| 8 | 1be76ed7cad5977c | INDOOR | pool table close-up (red felt) |
| 9 | 1cadca03df8e185 | INDOOR | flower arrangement on stand |
| 10 | 1eecb01fe2b07d33 | INDOOR | table tennis |
| 11 | 1fb73a012d2915d6 | OUTDOOR | outdoor card/casino table under canopy |
| 12 | 1fd97b32298d03ae | OUTDOOR | patio, wicker chair, brick wall |
| 13 | 208e95b8f33fecda | INDOOR | kids bedroom |
| 14 | 2198b226f97e2714 | INDOOR | chess tournament |
| 15 | 227baf99c9e2c2b8 | INDOOR | banquet hall round tables |
| 16 | 273121f76dc580cb | INDOOR | pub/bar interior |
| 17 | 2b2c4fe6d63a13e4 | INDOOR | living room + dining table |
| 18 | 30803688883a605 | INDOOR | conference room / podium |
| 19 | 388e9c592f49ac9b | OUTDOOR | picnic table in park |
| 20 | 3a71be7ae113e593 | INDOOR | cafe/restaurant dining area (indoor) |
| 21 | 3bbc38b3beafe343 | INDOOR | hotel bedroom |
| 22 | 4afc9fce9b1398c0 | INDOOR | craft room |
| 23 | 4cc5578f7628abdc | INDOOR | classroom/cafeteria |
| 24 | 453f8fa304263f470 | INDOOR | dresser close-up |
| 25 | 55f167e55cd2019c | INDOOR | kids chess |
| 26 | 571e87b93aecab33 | INDOOR | living room |
| 27 | 58b8894b0151952e | INDOOR | living/dining room |
| 28 | 5a63bb668d149c2e | OUTDOOR | market stall under orange tent |
| 29 | 5c469ff89f50e948 | INDOOR | workshop workbench |
| 30 | 608fda8c976e0ac5 | INDOOR | hotel bedroom |
| 31 | 68907defc0c961e1 | INDOOR | hotel room |
| 32 | 6e9dcdbee43b0346 | INDOOR | books on table close-up |
| 33 | 6f03523065fa0ea5 | INDOOR | office chair + laptop table |
| 34 | 73c4177f8fa2af3c | OUTDOOR | painted stools on cobblestone (borderline, market?) |
| 35 | 755984fd914761e9 | INDOOR | pub interior |
| 36 | 8b1cc95385a22519 | INDOOR | dining-table showroom |
| 37 | 8d0b1e22cc02c96a | INDOOR | computer desk |
| 38 | 8f87a792d7e14002 | INDOOR | museum display case |
| 39 | 9532416c7048a161 | INDOOR | pie close-up |
| 40 | 964e1a1bf1d7db6d | INDOOR | banquet table setting |
| 41 | 96b573942e14da60 | INDOOR | bunk beds |
| 42 | 980bfb374c3ec75e3 | INDOOR | hotel room |
| 43 | 9b0861c3fa756c20 | INDOOR | gymnastics arena |
| 44 | 9ba56debce7e20d8c | INDOOR | curtain + small table |
| 45 | acf206d933e61a9e | INDOOR | loom workshop |
| 46 | ad2e6307c9ad4846 | INDOOR | shrine/altar room |
| 47 | b71159cebfb83e6e | INDOOR | inside van/RV |
| 48 | b68978429f86bd71 | INDOOR | wooden tabletop close-up |
| 49 | beb9bf6ac0d901c | INDOOR | fish market |
| 50 | d03a9e6293d19e28 | OUTDOOR | house patio, plastic chairs + table |
| 51 | df0179678dcd6762 | INDOOR | commercial kitchen |
| 52 | e35f7991de597ae8 | INDOOR | xylophone/marimba close-up |
| 53 | e6d27669b2efb650 | INDOOR | living room |
| 54 | e9e16dd0b766b2f40 | INDOOR | living room + coffee table |
| 55 | f04b1b8d0d4abb48 | INDOOR | table with fruit bowl |
| 56 | f5c4e42a32fecf0 | OUTDOOR | lawn bowls green |
| 57 | f5fda4d654b83316 | INDOOR | garage |
| 58 | fce8194fb48c500 | INDOOR | white living room |
| 59 | fd1088e194f01b60 | INDOOR | living room, red sofa |

## Verdict: STOP — OID full download NAHI karna

- Outdoor-ish fraction **13.3% (8/60)**, 30% threshold se bahut neeche.
  95% CI roughly 6–24% — threshold se upar jaane ka imkaan nahi.
- Generic `Table` class bahut broad hai: pool tables, ping-pong, card tables,
  xylophone, bowls lawn, product shots, close-ups — target domain (restaurant
  tables, wide corner view) se door.
- `Kitchen & dining room table` (target ke qareeb tareen class) sample me sirf
  3/60 images me thi — train split me bhi rare hogi.
- **Aage koi OID download nahi kiya** (task ke STOP rule ke mutabiq).
  Roboflow / teacher-labeling ab primary raaste hain — parent ka faisla darkaar hai.

## Files

- `sample_ids.txt` — 60 sampled `validation/<id>` lines (seed 42)
- `sample_classes.txt` — per-image table classes
- `images/` — 60 JPGs, 15 MB
- `sheet_1.jpg` … `sheet_6.jpg` — contact sheets used for review
- `../validation-annotations-bbox.csv` — OID val bbox annotations (25 MB)
