# TS1 run 4 ep9 (512-trained) — retest on the SAME footage as run 2/run 3

**Date:** 2026-11-18 · **Model:** `run4-ep9/best.pt`
(epoch 9, val mAP@0.5 **0.4409** — person 0.5303, chair 0.0731,
dining table **0.7193**; 512×512 input, 5,227,211 params) ·
**Method:** wahi scripts, wahi clips, wahi counting — sirf checkpoint
+ input size badla (`run4_retest.py`, 1 fps, decode 0.05, filter
@0.3/@0.2). Run-3 ki files ko haath nahi lagaya; sab outputs isi dir
me hain. **512 is ka NATIVE input hai** (is par train hua) — run-3
ke 512 test se farq hai, jahan 512 ek inference trick tha aur model
320-trained tha. **320 control NAHI chalaya** — zaroorat nahi pari:
512 par 142 tables mile (harness kaam kar raha hai, max table 0.635
ek sahi foreground table par).

**Ahem caveat:** run-4 ka val set bhi TableMate/teacher frames rakhta
hai (training jaisa data), is liye val table mAP 0.7193 asal duniya se
zyada achha lag sakta hai — run 3 par bhi yehi caveat tha. Ye retest
hi imaandaar check hai.

## Headline — imaandaar faisla

**Door ki tables ABHI BHI NAHI mili — 512-native training ne masla
hal NAHI kiya.** Aankh se tasdeeq-shuda alag sahi tables: **2/89
(~2%) — run 3 ke barabar.** Wahi 2 Supladoz foreground tables
(teal + safed); Marunuma 0/48, Lyn's ki asal tables 0, Supladoz ki
~33 door wali tables 0. **Lekin model behtar zaroor hua hai:**
val mAP 0.412 → 0.4409; safed foreground table ka score 0.43 →
0.635; counter FP kamzor ho gaya (0.64 → 0.26, 50/60 → 21/60
frames); DJ-booth FP bhi kam (~58 → 14 frames); close-up me sahi
tables 2 → 3. **Aur ek naya ishara:** model door ki tables ko ab
DEKHTA hai — ghalat class se (door ki table par person box ya chair
box lagata hai). Signal aa raha hai, class ka faisla ghalat hai. Ye
data/labeling ka masla hai, resolution ka nahi.

**Verdict: (b) — run 4 abhi poori nahi.** Baaqi 4 epochs (10–13,
~61 min) Colab par resume karna sasta hai aur kar lena chahiye,
lekin imaandaari se: **usi data par 4 aur epochs se door ki tables
milne ki umeed NAHI** — val table mAP 0.701 → 0.7193 ka chhota faida
hi batata hai. Asal hal door ki tables ka LABELED data hai
(Supladoz ke 723 long-clip base frames, wahi camera) ya per-camera
crop — ye faisla parent/Zain ka hai.

## (a) Live restaurant — wide corner view (180 frames, 512 input)

| Stream | Tables nazar (aankh se) | Run 4 tables @0.3 | Run 4 tables @0.2 | Run 3 tables @0.3 | Run 3 tables @0.2 | Max table run 4 | Max table run 3 | Persons @0.2 (r4 / r3) | Chairs @0.2 (r4 / r3) |
|---|---|---|---|---|---|---|---|---|---|
| Marunuma, Japan | ~48 | 0 | 0 | 0 | 0 | 0.128 | 0.109 | 10 / 4 | 0 / 0 |
| Lyn's Food Haus, Davao | ~6 | 0 | 21 | 44 | 50 | 0.261 | 0.639 | 184 / 213 | 6 / 44 |
| Supladoz Restobar, Davao | ~35 | 60 | 121 | 115 | 178 | 0.635 | 0.434 | 63 / 4 | 39 / 60 |
| **Total** | **~89** | **60** | **142** | **159** | **228** | — | — | **257 / 221** | **45 / 104** |

### Aankh se check — kaunsa number asal hai, kaunsa FP (14 frames dekhe)

- **Supladoz @0.2 — wahi 2 SAHI tables, mustaqil.** Teal (0.24–0.26)
  + safed (0.21–0.24) foreground tables, 33/60 frames me exactly 2.
  Dono sahi FREE (occupancy demo dekho — 0 BOOKED, 2 FREE, sahi).
- **Supladoz @0.3 — sirf 1 table/frame reh gayi (safed wali).**
  Teal table 0.3 se neeche gir gayi (0.21–0.26) — run 3 me dono
  0.37/0.40 par thi. Safed table mazboot hui (max 0.635), teal
  kamzor — ajeeb asymmetry, lekin har frame me dikhai di.
  Teal 13 frames me 0.2 se bhi neeche chali jati hai (flicker).
- **Supladoz @0.2 — teesri "table" phir DJ booth FP hai.** 14
  frames me teesra box (2 dekhe: t004, t016 — dono DJ booth/stage
  ka bara box). Run 3 me ye ~58 frames me tha — kam ho gaya hai,
  khatam nahi hua.
- **Door ki tables — model dekhta hai, pehchanta nahi.** Supladoz
  t004/t016 me door ki orange table par **person box** (laal),
  occupancy demo me door ki table par **chair box** (neela). Run 3
  me wahan kuch bhi nahi tha (Supladoz persons 4 → 63 — ye zyada
  tar door ki tables par person FPs hain). Signal hai, class
  ghalat hai.
- **Lyn's — 21 "tables" = phir counter FP.** Food counter (rice
  cookers + peela front) par table box (0.21–0.26), 21/60 frames
  me, sab verdict galat OCCUPIED. Run 3 se kamzor + kam (50/60,
  0.5–0.64 tha) — behtari hai, hal nahi. Asal green plastic tables
  + foreground white table abhi bhi miss.
- **Lyn's chairs — sampled 1 SAHI hai.** Teal plastic chair (0.22–
  0.25) t002/t012 me sahi pakri. (6 me se 1 check ki.)
- **Marunuma — abhi bhi 0, tasdeeq ho gayi.** ~48 tables par
  kursiyan ulti rakhi hain, tabletop chhupa hua hai. Max table
  0.128 (run 3: 0.109 — farq na hone ke barabar).

### Verdicts (@0.2, 25% rule)

- Supladoz: 2 occ / 119 empty — empty verdicts sahi hain (hall
  khaali hai); 2 occ ki wajah person FP lagti hai (tasdeeq nahi ki
  — demo frame t000 par 0 BOOKED sahi hai).
- Lyn's: 21 occ / 0 empty — sab galat (counter FP + passers-by).
- Marunuma: 0 / 0 — koi verdict bana hi nahi.

## (b) Close-up clips — outdoor (197 frames @0.2, 512 input)

| Clip | Frames | Run 4 tables @0.2 | Run 3 tables @0.2 | Run 4 sahi | Run 3 sahi | Max table run 4 | Max table run 3 | Persons @0.2 (r4 / r3) | Chairs @0.2 (r4 / r3) |
|---|---|---|---|---|---|---|---|---|---|
| nyc_outdoor_dining_street_1 | 60 | 3 | 1 | 2 | 1 | 0.294 | 0.302 | 271 / 176 | 13 / 9 |
| nyc_outdoor_dining_street_2 | 60 | 1 | 1 | 1 | 1 | 0.208 | 0.207 | 372 / 266 | 12 / 2 |
| nyc_outdoor_dining_closeup | 32 | 0 | 0 | 0 | 0 | 0.148 | 0.139 | 102 / 64 | 5 / 6 |
| la_empty_patio_tables | 45 | 0 | 0 | 0 | 0 | 0.165 | 0.194 | 39 / 17 | 18 / 7 |
| **Total** | **197** | **4** | **2** | **3** | **2** | — | — | **784 / 523** | **48 / 24** |

- **Close-up thora BEHTAR hua hai (3 sahi vs 2).** street_1 t003:
  white-cloth table sahi OCCUPIED (0.2x); t034: box dhang se
  chair par hai lekin asal occupied table par hai, verdict sahi;
  t015: **FP** — poore frame ki chaudi fence par table box (0.21).
  street_2 t019: chhoti lakri ki table sahi OCCUPIED (0.21).
- **LA ki bari gol table abhi bhi miss** — teeno runs me. Side se
  gol table (patli ellipse) model ki table-concept se match nahi
  karta.
- Persons 523 → 784: zyada detections, zyada tar sahi diners /
  pedestrians (frames me dekhe) — lekin FPs bhi barhe hain.

## Persons / chairs (secondary)

- **Persons — mixed.** Supladoz me 4 → 63 — zyada tar door ki
  tables par person FPs (upar dekho). Lyn's me 213 → 184 (qareebi
  log sahi). Marunuma 4 → 10 (staff abhi bhi zyada tar miss).
- **Chairs — kam, lekin sampled sahi.** Lyn's 44 → 6 (sampled 1
  sahi), Supladoz 60 → 39 (fan FP 0.29–0.31 abhi bhi hai, 60/60
  frames). Val chair mAP 0.073 (run 3: 0.064) — halki behtari.
  Chair-level occupancy (Phase 2) ke liye abhi chairs kaafi nahi
  hain.

## Latency (is VM ki CPU par, 512 input)

- PyTorch forward: mean **388 ms**, median 397 ms (n=60)
- End-to-end (preprocess + decode): mean **401 ms** → ~2.5 fps
- 1 fps budget ke andar hai. (Run-3 ke 512 test se milta-julta:
  283–459 ms.)

## 512-native training ne door ki tables kyun nahi pakri?

1. **512 sirf 1.6× pixels deta hai.** Door ki table 320 par ~10×8
   px thi, 512 par ~16×13 px — phir bhi stride-8 feature map par
   ~2 cells. Object abhi bhi chhota hai; scale ka masla hal nahi
   hua, sirf thora kam hua.
2. **Training data me door ki tables ki supervision nahi hai.**
   Teacher labels + TableMate zyada tar qareebi views hain — model
   ne kabhi 16px ki table dekh kar seekha hi nahi. Isi liye wo
   door ki cheez ko dekh to leta hai (person/chair box) lekin
   "table" nahi kehta.
3. **Sirf 9 epochs** — lekin ep9 val table mAP 0.7193 (run 3:
   0.701) ka chhota faida batata hai ke 4 aur epochs se bhi bara
   farq nahi aayega. Val set me qareebi tables hain; door ki
   tables val me bhi nahi hain.

## Faisla: run 4 poori hai?

**Nahi — (b).** Door ki tables 2/89 (~2%), run 3 ke barabar.
Baaqi 4 epochs resume karna sasta hai (~61 min Colab) — kar lena
chahiye, lekin us se door ki tables ki umeed mat rakho. Asal agle
qadam (faisla parent/Zain ka):

1. **Door ki tables ka labeled data** — Supladoz ke 723 long-clip
   base frames (wahi camera, door ki tables) ko Grounding DINO se
   label karo + run 5 me shamil karo. Yehi asal hal lagta hai.
2. **Per-camera native-resolution crop** — camera fixed hota hai;
   dining area ka crop (native resolution) full-frame ki jagah.
   Test nahi hua.
3. **Multi-scale training** (320/416/512 mix) + chhoti objects par
   zor — run 5 ka design sawal.

## Files (isi dir me)

- `closeup_results.json`, `live_results.json` — per-frame numbers
- `latency_512.json` — 512 latency bench
- `annotated-closeup/`, `annotated-live/` — tamam annotated frames
- `demo/` — occupancy overlays + saboot frames:
  - `demo_occ_supladoz_t000.jpg` — 2 tables, 0 BOOKED, 2 FREE (sahi)
  - `demo_occ_lyns_t012.jpg` — 1 table, 1 galat BOOKED (counter FP)
  - `demo_supladoz_1_table_at_03.jpg` — @0.3 sirf safed table bachi
  - `demo_supladoz_2_true_tables_plus_DJbooth_FP.jpg` — @0.2: 2 sahi + DJ booth FP
  - `demo_lyns_first_table_t012.jpg` — counter FP (0.26)
  - `demo_marunuma_still_zero.jpg` — abhi bhi 0
  - `demo_closeup_true_table_OCCUPIED.jpg` — street_1 t003, sahi OCCUPIED
  - `demo_closeup_fence_FP.jpg` — street_1 t015, fence par FP box
  - `chair_check_lyns_t002.jpg` — chair 0.22 sahi hai
- `run4_retest.py`, `render_demos.py` — scripts
  (run-3 ke scripts reuse kiye, sirf checkpoint + img_size 512)
