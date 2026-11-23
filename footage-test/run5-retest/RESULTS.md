# TS1 run 5 (best, ep13, 512-trained) — retest on the SAME footage as run 2/3/4

**Date:** 2026-11-22 · **Model:** `run5/train-output/checkpoints-run5/best.pt`
(epoch 13, val mAP@0.5 **0.5232** — person 0.5058, chair 0.3857,
dining table **0.6781**; 512×512 input, 5,227,211 params) ·
**Method:** wahi scripts, wahi clips, wahi counting — sirf checkpoint
badla (`run5_retest.py`, 1 fps, decode 0.05, filter @0.3/@0.2).
Run-3/run-4 ki files ko haath nahi lagaya; sab outputs isi dir me
hain. **512 is ka NATIVE input hai.** **320 control NAHI chalaya** —
zaroorat nahi pari: 512 par 266 tables mile (harness kaam kar raha
hai, max table 0.62 ek FP par, 0.52 ek sahi table par).

**Training (Kaggle T4, kernel `ts1-run5-gpu-14-epochs`):** 14/14 epochs,
loss 1.665 → 1.056, finite throughout (koi NaN nahi), ~16 min/epoch.
Val (500-image subset, har 5 epochs): ep4 0.4489, ep9 0.5223,
ep13 **0.5232**. Val ep9 → ep13 taqreeban flat (0.5223 → 0.5232) —
model plateau par hai.

**Ahem caveat:** run-5 ka val set run-4 se sakht hai (8,312 images,
door ki tables wale run-5 frames shamil) — is liye val table mAP
0.7193 → 0.6781 ka girna seedha "table kharab hua" nahi kehta. Ye
retest hi imaandaar check hai.

## Headline — imaandaar faisla

**Target MISS hua — lekin progress asal hai.** Aankh se tasdeeq-shuda
alag sahi tables: **4 stable (+1 flicker) / 89 (~5%)** — run 4 ke
2/89 (~2%) se **dogna**, lekin 20–30% wale target (18–27 tables) se
bahut door. **Door ki tables ABHI BHI NAHI mili — Marunuma 0/46,
Supladoz 0/33, Lyn's ki asal tables 0/6 stable.** Jo mila wo ye hai:
Marunuma ki 2 FOREGROUND wali CLOSED tables (kursiyan ulti, run 4 me
0 thi) ab pakri jati hain, aur close-up recall bahut barha hai.
**Chair mAP 5× barha (val 0.073 → 0.386).** Lekin FPs bhi mazboot
hue hain: Lyn's counter FP, DJ booth FP aur fan chair FP — teeno
run 4 se zyada strong hain. Model zyada "bolne" laga hai (266 vs
142 raw detections) — recall barha, precision gira.

**Verdict: run 5 ek qadam aage hai, manzil nahi.** Door ki tables ka
masla is data se hal NAHI hua — wajah neeche (error analysis). Run 6
ke liye asal kaam: door ki tables ke BEHTAR labels (teacher khud
door ki tables miss karta hai) + chhoti objects ke liye architecture
(P2 level).

## (a) Live restaurant — wide corner view (180 frames, 512 input)

| Stream | Tables nazar (aankh se) | Run 5 tables @0.3 | Run 5 tables @0.2 | Run 4 tables @0.3 | Run 4 tables @0.2 | Max table r5 | Max table r4 | Persons @0.2 (r5 / r4) | Chairs @0.2 (r5 / r4) |
|---|---|---|---|---|---|---|---|---|---|
| Marunuma, Japan | ~48 | 61 | 79 | 0 | 0 | 0.52 | 0.128 | 46 / 10 | 69 / 0 |
| Lyn's Food Haus, Davao | ~6 | 44 | 46 | 0 | 21 | 0.62 | 0.261 | 210 / 184 | 69 / 6 |
| Supladoz Restobar, Davao | ~35 | 124 | 141 | 60 | 121 | 0.57 | 0.635 | 141 / 63 | 60 / 39 |
| **Total** | **~89** | **229** | **266** | **60** | **142** | — | — | **397 / 257** | **198 / 45** |

Per-frame table counts @0.2: Marunuma {1: 41, 2: 19} — har frame me
1–2; Lyn's {0: 15, 1: 44, 2: 1}; Supladoz {2: 39, 3: 21} — har frame
me 2–3.

### Aankh se check — kaunsa number asal hai, kaunsa FP (13 frames dekhe)

- **Marunuma — 2 SAHI tables, dono foreground (NAYA).** Right wali
  bari CLOSED table (kursiyan ulti, max 0.52, har frame me) + neeche
  wali aadhi table (19/60 frames @0.2). Run 4 me yahan 0 tha — ye
  run 5 ki sab se bari jeet hai: model ne CLOSED (chairs-up) pattern
  seekh liya. Baqi ~46 door/mid tables abhi bhi 0 — koi frame 2 se
  zyada tables nahi dikhata, is liye door ka koi table kabhi nahi
  pakra gaya.
- **Marunuma — person FP abhi bhi hai.** t007 me ulti kursiyon wali
  table par laal person box (ghalat). Staff member sahi pakra jata
  hai (0.2x).
- **Lyn's — 1 table/frame = phir counter FP, AUR MAZBOOT.** Food
  counter (rice cookers + peela front) par table box, 44/60 frames
  @0.3 (run 4: 0/60!) aur max 0.62 (run 4: 0.26). **Ye regression
  hai** — run 5 ne counter-suppression kho di. Mumkina wajah: teacher
  labels me counter-as-table boxes jo FP filter ke 3 regions (Supladoz
  booth, Bankerohan, Lodis) se bahar the. Asal green plastic tables
  sirf ~1 frame me flicker kar ke dikhi (t011, loose box) — stable
  nahi. Foreground white table kabhi nahi pakri gayi.
- **Lyn's chairs — zyada tar sahi.** Teal plastic chairs (0.36–0.40)
  sahi pakri jati hain; ek chair box aurat ki taangon par bhi hai (FP).
- **Supladoz — wahi 2 SAHI tables (teal 0.43–0.48 + safed), mustaqil.**
  Dono sahi FREE (occupancy demo: 0 BOOKED, 2 FREE, sahi). Teesra box
  (21/60 frames @0.2, 4/60 @0.3) **phir DJ booth FP hai** (0.37–0.57)
  — 468 booth boxes filter karne ke bawajood model booth ko table
  kehta hai. Run 4 se thora zyada (14 → 21 frames).
- **Supladoz chairs = fan FP.** 60 chairs / 60 frames = har frame me
  exactly 1 — wo fan hai (chair 0.62–0.69, run 4 me 0.29–0.31 tha).
  Asal chairs (brown plastic, foreground) kabhi nahi pakri gayin.
- **Door ki tables — ab bhi "dekhta hai, pehchanta nahi".** Supladoz
  persons 63 → 141: zyada tar door ki tables/kursiyon par person FPs
  (laal boxes door ki laal kursiyon par). Signal mazboot hua, class
  abhi bhi ghalat hai.

### Verdicts (@0.2, 25% rule)

- Supladoz: 20 occ / 121 empty — empty verdicts sahi hain (hall
  khaali hai); occ verdicts DJ-booth FP + person FPs ki wajah se
  galat hain. Demo frame t000 par 0 BOOKED sahi hai.
- Lyn's: 46 occ / 0 empty — sab galat (counter FP + passers-by).
- Marunuma: 26 occ / 53 empty — occ verdicts zyada tar galat hain
  (staff ka passers-by + person FP table ke qareeb aane se); empty
  verdicts sahi hain (hall khaali hai).

## (b) Close-up clips — outdoor (197 frames @0.2, 512 input)

| Clip | Frames | Run 5 tables @0.2 | Run 4 tables @0.2 | Run 5 sampled sahi | Run 4 sahi | Max table r5 | Max table r4 | Persons @0.2 (r5 / r4) | Chairs @0.2 (r5 / r4) |
|---|---|---|---|---|---|---|---|---|---|
| nyc_outdoor_dining_street_1 | 60 | 71 | 3 | 2 (t000) | 1 | 0.551 | 0.294 | 165 / 271 | 27 / 13 |
| nyc_outdoor_dining_street_2 | 60 | 98 | 1 | 5 (t019) | 1 | 0.559 | 0.208 | 205 / 372 | 19 / 12 |
| nyc_outdoor_dining_closeup | 32 | 31 | 0 | 2 (t001) | 0 | 0.360 | 0.148 | 71 / 102 | 41 / 5 |
| la_empty_patio_tables | 45 | 22 | 0 | 1 (t000) | 0 | 0.468 | 0.165 | 15 / 39 | 60 / 18 |
| **Total** | **197** | **222** | **4** | **~10 sampled** | **2** | — | — | **456 / 784** | **147 / 48** |

- **Close-up recall bahut barha, precision giri.** street_2 t019 me
  5 sahi tables ek frame me (run 4 me kul 1 thi); closeup t001 me
  occupied table sahi pakri (0.31, verdict sahi); LA me door wali
  chhoti green table mili (0.34). Lekin FPs bhi naye hain: street_1
  t000 me pavement par BARA table box (aadha frame!), aurat ke
  torso par table box, planter par table box. **LA ki bari gol
  foreground table abhi bhi miss** — chaaron runs me (side se gol
  table, patli ellipse).
- Persons 784 → 456 (kam person detections — kuch persons ab tables/
  chairs ke tor par classify hote hain); chairs 48 → 147 (3×).

## Persons / chairs (secondary)

- **Persons — mixed.** Live me 257 → 397 — zyada tar door ki
  cheezon par FPs. Close-up me 784 → 456 — kam FPs, lekin kuch sahi
  persons bhi miss hue hain.
- **Chairs — val me 5×, live me mixed.** Val chair mAP 0.073 →
  0.386. Live counts 45 → 198, lekin Supladoz ke 60 sirf fan FP
  hain. Lyn's ki teal chairs sahi hain; Marunuma ki ulti kursiyan
  kabhi chair, kabhi table, kabhi person ke tor par detect hoti
  hain. Chair-level occupancy (Phase 2) ke liye abhi bhi kaafi nahi.

## Latency (is VM ki CPU par, 512 input)

- PyTorch forward: mean **420 ms**, median 404 ms (n=60)
- End-to-end (preprocess + decode): mean **545 ms** → ~1.8 fps
- 1 fps budget ke andar hai (run 4 se thora slow — zyada detections
  ki wajah se decode mehnga hai).

## Run 5 ne door ki tables kyun nahi pakri? (error analysis — run 6 ke liye)

1. **Teacher khud door ki tables miss karta hai.** Grounding DINO ki
   Marunuma recall sirf ~25% thi — student wo seekh hi nahi sakta jo
   teacher ne label hi nahi kiya. 8,358 teacher table boxes zyada tar
   qareebi/mid tables hain; 2,613 frames ki door ki tables zyada tar
   UNLABELED reh gayin (ya teacher ne unhe person/chair kaha).
2. **Scale abhi bhi masla hai.** Door ki table 512 par ~16×13 px —
   stride-8 feature map par ~2 cells. Architecture me P2 (stride-4)
   level nahi hai jo chhoti objects pakre.
3. **Model zyada bolne laga, FPs mazboot hue.** Counter/DJ-booth/fan
   FPs run 4 se strong hain — naye data ne in patterns ko reinforce
   kiya (teacher ke counter-as-table labels jo 3 filtered regions se
   bahar the; OID ki generic images). FP filter sirf 3 regions par
   tha — kaafi nahi tha.
4. **Val plateau.** ep9 → ep13 val 0.5223 → 0.5232 (flat) — isi data
   + recipe par mazeed epochs se faida nahi hoga.

## Run 6 ke liye tajweez (faisla parent/Zain ka)

1. **Behtar teacher labels (sab se ahem):** Grounding DINO ko CROPS
   par chalao (har frame 2×2 tiles, tiles par label, phir merge) —
   door ki tables tiles me bari nazar aayengi aur label hongi. Ya
   door ki tables ke chhote set par human verification.
2. **P2 detection level (stride 4)** — chhoti objects ke liye
   architecture change; latency cost check karna parega.
3. **Counter class (Phase 2, ab zaroori):** counter FP sab se bara
   precision masla hai — alag counter class is ko khatam karegi.
   Saath hi DJ-booth/fan jese fixed FPs ke liye negative mining.
4. **Inference-side filter:** table boxes jo frame ka >25% hon, drop
   karo (pavement/fence mega-FPs khatam). Training me ye rule tha,
   inference me nahi hai.
5. **Copy-paste augmentation:** chhoti table crops ko training images
   me door wale scales par chipkana.

## Files (isi dir me)

- `closeup_results.json`, `live_results.json` — per-frame numbers
- `latency_512.json` — 512 latency bench
- `annotated-closeup/`, `annotated-live/` — sampled annotated frames
- `demo/` — occupancy overlays + saboot frames:
  - `demo_occ_supladoz_t000.jpg` — 2 tables, 0 BOOKED, 2 FREE (sahi)
  - `demo_occ_lyns_t000.jpg` — 1 table, 1 galat BOOKED (counter FP)
  - `demo_marunuma_first_tables_t033.jpg` — Marunuma ki pehli 2 sahi
    tables (max 0.52), CLOSED pattern pakra gaya
  - `demo_supladoz_2true_plus_DJbooth_t021.jpg` — 2 sahi + DJ booth FP
  - `demo_closeup_5_true_tables_t019.jpg` — street_2, ek frame me
    5 sahi tables
  - `demo_closeup_FPs_t000.jpg` — street_1, pavement + torso FPs
  - `chair_check_lyns_t000.jpg` — Lyn's teal chair sahi (0.40)
- `run5_retest.py`, `render_demos.py` — scripts
  (run-4 ke scripts reuse kiye, sirf checkpoint badla)
- Model: `run5/train-output/checkpoints-run5/best.pt` (ep13,
  63,005,342 B) + `history.json`; kernel log:
  `run5/train-output/ts1-run5-gpu-14-epochs.log`
