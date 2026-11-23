# TS1 run 3 (best.pt) — retest on the SAME footage as run 2

**Date:** 2026-11-17 · **Model:** `kaggle-run3-gpu/checkpoints-gpu/best.pt`
(epoch 9, val mAP@0.5 **0.412** — person 0.471, chair 0.064,
dining table **0.701**; train loss 1.664 → 1.010, 14/14 epochs) ·
**Method:** wahi scripts, wahi clips, wahi counting — sirf checkpoint
badla (`footage_test.py` + `live_restaurant_test.py`, 1 fps, decode
0.05, filter @0.3/@0.2). Run-2 ki files ko haath nahi lagaya; sab
outputs isi dir me hain.

**Ahem caveat:** run-3 ka val set TableMate/teacher frames bhi rakhta
hai (training jaisa data), is liye val mAP 0.701 asal duniya se zyada
achha lag sakta hai. Ye retest hi imaandaar check hai — neeche wahi
numbers hain.

## Headline — imaandaar faisla

**Wide-view tables ABHI PARTIALLY kaam karti hain — qareebi tables
haan, door wali nahi.** Pehli dafa hamare apne model ne live footage
par sahi tables pakri hain: Supladoz ki 2 foreground tables har frame
me (0.37 score, sahi EMPTY verdicts). **Lekin door ki tables abhi bhi
0 hain** — Marunuma me 0/48, Supladoz ki ~33 door wali tables miss,
Lyn's ki asal tables miss. **Aur ek NAYA masla aa gaya hai:** model ne
teacher se "counter = table" seekh liya hai — Lyn's ke 50 "tables"
asal me food counter ka FP hai, har frame me 1. **Khaas number ye
hai: ~89 nazar aane wali tables me se model ne sirf 2 alag sahi
tables pakri hain (~2%).** 228 wala @0.2 total dhokha hai — us me
counter FP + DJ-booth FP shamil hain.

## (a) Live restaurant — wide corner view (180 frames)

| Stream | Tables nazar (aankh se) | Run 3 tables @0.3 | Run 3 tables @0.2 | Run 2 tables @0.2 | Max table run 3 | Max table run 2 | Persons @0.2 (r3 / r2) | Chairs @0.2 (r3 / r2) |
|---|---|---|---|---|---|---|---|---|
| Marunuma, Japan | ~48 | 0 | 0 | 0 | 0.109 | 0.121 | 4 / 8 | 0 / 1 |
| Lyn's Food Haus, Davao | ~6 | 44 | 50 | 0 | 0.639 | 0.106 | 213 / 287 | 44 / 0 |
| Supladoz Restobar, Davao | ~35 | 115 | 178 | 0 | 0.434 | 0.076 | 4 / 100 | 60 / 0 |
| **Total** | **~89** | **159** | **228** | **0** | — | — | **221 / 395** | **104 / 1** |

### Aankh se check — kaunsa number asal hai, kaunsa FP (9 frames dekhe)

- **Supladoz @0.3 — 2 SAHI tables, mustaqil.** Teal + safed
  foreground tables (0.37/0.40), 56/60 frames me exactly 2, dono
  sahi EMPTY. Pehli dafa hamare model ka apna BOOKED/FREE verdict
  live footage par sahi bana (demo dekho).
- **Supladoz @0.2 — teesri "table" FP hai.** DJ booth / stage ka bara
  box (0.21) har frame me table ban jata hai. @0.2 ki chair bhi FP
  hai — khara fan (0.30), 60/60 frames me wahi 1 chair.
- **Lyn's — 50 "tables" = 1 counter FP har frame me.** Food counter
  (rice cookers + peela front) par table box (0.5–0.64), aur paas se
  guzarte logon ki wajah se har verdict galat OCCUPIED. Asal green
  plastic tables + foreground white table abhi bhi miss. Ye teacher
  ka FP hai jo model ne seekh liya (teacher ne bhi counter ko table
  label kiya tha).
- **Lyn's chairs — sampled 1 SAHI hai.** Green plastic chair (0.21)
  t=0 frame me sahi pakri. (44 me se sirf 1 check ki — sab sahi hain
  ye dawa nahi.)
- **Marunuma — abhi bhi 0, tasdeeq ho gayi.** ~48 tables par kursiyan
  ulti rakhi hain, tabletop chhupa hua hai — model ko kuch nazar nahi
  aata. Staff shakhs bhi miss (sirf 4 persons @0.2, 60 frames me).

### Verdicts (@0.2, 25% rule)

- Supladoz: 1 occ / 177 empty — empty verdicts zyada tar sahi hain
  (hall khaali hai); 1 occ ek person-FP ki wajah se galat hai.
- Lyn's: 50 occ / 0 empty — sab galat (counter FP + passers-by).
- Marunuma: 0 / 0 — koi verdict bana hi nahi.

## (b) Close-up clips — outdoor (197 frames @0.2)

| Clip | Frames | Run 3 tables @0.2 | Run 2 tables @0.2 | Run 3 max table | Run 2 max table | Persons @0.2 (r3 / r2) | Chairs @0.2 (r3 / r2) |
|---|---|---|---|---|---|---|---|
| nyc_outdoor_dining_street_1 | 60 | 1 (sahi, 0.30) | — | 0.302 | 0.214 | 176 / — | 9 / — |
| nyc_outdoor_dining_street_2 | 60 | 1 (sahi, 0.21) | — | 0.207 | 0.176 | 266 / — | 2 / — |
| nyc_outdoor_dining_closeup | 32 | 0 | — | 0.139 | 0.219 | 64 / — | 6 / — |
| la_empty_patio_tables | 45 | 0 | — | 0.194 | 0.256 | 17 / — | 7 / — |
| **Total** | **197** | **2 (dono sahi)** | **6 (5 sahi)** | — | — | **523 / 751** | **24 / 36** |

(Run 2 ke per-clip @0.2 counts record me nahi — sirf total 6/751/36
darj hai. Max scores dono runs ke decode-0.05 diagnostic hain.)

- **Close-up outdoor thora BURA hua hai (2 vs 6).** Dono run-3 tables
  sahi hain (street_1 ki white-cloth table 0.30 OCCUPIED, street_2 ki
  canopy wali tables 0.21 OCCUPIED — dono verdict sahi), lekin run 2
  se kam mili. Wajah: run-3 ka data indoor-heavy hai (TableMate +
  Davao eateries) — model indoor tables ki taraf shift ho gaya.
- **LA ki bari gol table abhi bhi miss** — dono runs me. Aasan case
  tha, side se gol table (patli ellipse) model ki table-concept se
  match nahi karta.
- Persons 751 → 523: kam detections, zyada tar FP kam hue (Supladoz
  live me 100 → 4 is ka saboot hai). Baithe diners abhi bhi miss
  hote hain.

## Persons / chairs (secondary)

- **Persons — saaf behtar.** Supladoz ke stacked-chair FPs khatam
  (100 → 4 @0.2). Qareebi log sahi pakre jate hain; door/baithe log
  abhi bhi miss (Marunuma staff, Lyn's ka baitha diner).
- **Chairs — mixed.** Lyn's me 0 → 44 (sampled 1 sahi). Supladoz me
  60 detections lekin wahi 1 fan-FP repeat ho raha hai. Val chair mAP
  0.064 (run 2: 0.066) — val par koi behtari nahi, live par thori hai.
  Chair-level occupancy (Phase 2) ke liye abhi chairs kaafi nahi hain.

## Faisla: wide-view tables ab kaam karti hain?

**Aadha haan.** Qareebi (bari) tables ab reliably detect hoti hain aur
unki FREE/BOOKED verdicts sahi bante hain — ye run 2 se asal
breakthrough hai, aur pehli dafa product ka core loop (table → status)
apne model se live footage par chala hai. **Lekin wide view ka asal
masla — door ki chhoti tables — abhi bhi hal nahi hua:** 320×320
resize ke baad door wali table ~10×8 px rehti hai, aur run-3 data ne
ye nahi badla. Marunuma (0/48) is ka saboot hai.

**Val mAP 0.701 ko seedha mat lena:** val set me wahi qism ka data
hai jis par train hua (TableMate/teacher indoor frames). Live
wide-view recall ~2/89 alag tables hai — yehi asal number hai.

## Agle qadam (tajweez — faisla parent/Zain ka)

1. **Door ki tables:** input 320 → 512, ya sliced inference run-3
   model ke saath dobara test karo (run 2 + slicing tables par fail
   hua tha, lekin run-3 model behtar hai). Supladoz base-store ke
   long-clip frames (wahi camera, door ki tables labeled) bhi madad
   karenge.
2. **Counter FP:** Phase 2 ka counter-table class hi asal hal hai
   (counter alag class banega to table se confuse nahi hoga). Short
   term: counter wali frames ko negative data ke tor par shamil karo.
3. **Outdoor patio:** close-up regression batata hai ke outdoor table
   data chahiye (run-3 mix indoor-heavy hai).

## Files (isi dir me)

- `closeup_results.json`, `live_results.json` — per-frame numbers
- `annotated-closeup/`, `annotated-live/` — tamam annotated frames
- `demo/` — 5 annotated demo frames + 2 occupancy overlays + 1 chair
  check frame:
  - `demo_supladoz_2_true_tables.jpg` — hero frame (2 sahi, FREE)
  - `demo_supladoz_same_2_tables_t005.jpg` — mustaqil mizaji ka saboot
  - `demo_supladoz_3rd_table_FP_DJbooth.jpg` — @0.2 FP (caveat)
  - `demo_lyns_counter_FP.jpg` — counter FP (caveat)
  - `demo_marunuma_still_zero.jpg` — abhi bhi 0 (caveat)
  - `demo_occ_supladoz_t000.jpg` — occupancy overlay, 2 FREE (sahi)
  - `demo_occ_lyns_t011_COUNTER_FP.jpg` — occupancy overlay, 1 galat
    BOOKED (caveat)
  - `chair_check_lyns_t000.jpg` — chair 0.21 sahi hai
- `verify_best.py`, `run3_retest.py`, `render_demos.py` — scripts
  (run-2 ke scripts reuse kiye, sirf checkpoint path badla)
