# TS1 run 3 (best.pt) — 512 input vs 2x2 slicing, live footage par

**Date:** 2026-11-17 · **Model:** `kaggle-run3-gpu/checkpoints-gpu/best.pt`
(epoch 9, val mAP@0.5 0.412) · **Frames:** wahi 180 live-restaurant
frames (Marunuma / Lyn's / Supladoz, 1 fps), threshold @0.2, decode
@0.05 · **Method:** `inference_512_slice.py` (CPU-only, koi training
nahi, koi Kaggle call nahi).

**Sawal:** kya bara input (512x512) ya 2x2 slicing (har tile 320x320,
20% overlap, cross-tile NMS IoU 0.5) door ki wide-view tables
dhoondhta hai jo full-frame 320 par miss hoti hain?

## Headline — DONO tareeqe FAIL hain

**Na 512, na slicing — door ki tables kisi se nahi mili, aur dono
320 baseline se BURAY hain.** 512 par table class poori tarah
khatam ho gayi (180 frames me **0 tables**, yahan tak ke 320 par
kaam karne wali 2 Supladoz tables bhi gayab — max table score sirf
0.086). Slicing par bhi **0 ASLI tables** — Lyn's ke 31 "tables"
wahi counter FP hai (2/2 sampled frames me tasdeeq), aur Supladoz
ki foreground tables tiles me 0.37 se gir kar 0.19 se neeche aa
gayeen (threshold se just neeche). **Aankh se tasdeeq-shuda alag
sahi tables: 512 = 0/89, sliced = 0/89, baseline 320 = 2/89.**

## Counts (@0.2, 180 frames)

| Stream (tables nazar) | 320 base tables | 512 tables | Sliced tables | Max table 320 | Max table 512 | Max table sliced |
|---|---|---|---|---|---|---|
| Marunuma (~48) | 0 | 0 | 0 | 0.109 | 0.103 | 0.107 |
| Lyn's (~6) | 50 (counter FP) | 0 | 31 (counter FP) | 0.639 | 0.150 | 0.314 |
| Supladoz (~35) | 178 (2 sahi + FP) | 0 | 0 | 0.434 | 0.086 | 0.193 |
| **Total** | **228 (2 sahi)** | **0** | **31 (0 sahi)** | — | — | — |

| Class @0.2 (kul 180 frames) | 320 base | 512 | Sliced |
|---|---|---|---|
| Persons | 221 | 308 | 556 |
| Chairs | 104 | 9 | 118 |
| Frames with table | 110* | 0 | 31 |

\* 320 baseline: Lyn's 50 + Supladoz 60 frames (Marunuma 0).

- **Persons barh gaye lekin zyada tar FP hain** — sliced par
  stacked chairs / furniture par person boxes (aankh se dekhe).
- **Chairs:** 512 par khatam (9), sliced par 320 jaisi (118).

## Aankh se check (6 frames dekhe — har method ke 3)

**512 (3 frames):**
- Supladoz t000: **0 table boxes** — teal + safed foreground tables
  (320 par 0.37/0.40) gayab. Sirf 1 person FP (stacked chairs).
- Lyn's t000: **0 table boxes** — counter FP bhi gayab (max 0.15).
  2 sahi persons. Asal tables abhi bhi miss.
- Marunuma t000 (annotated file me): 0 tables (counts se tasdeeq).

**Sliced (3 frames):**
- Lyn's t000 + t017: **counter FP barqarar** — "table OCCUPIED
  0.31" rice cookers wale counter par, dono frames me. Asal green
  plastic tables + foreground white table miss. 31/60 frames me
  wahi 1 FP (320 par 50/60 tha — kuch frames me counter tile
  boundary par kat jata hai ya score 0.2 se neeche rehta hai).
- Supladoz t000: **0 table boxes** — foreground tables tiles me
  miss (max 0.193). 3 person FPs (stacked chairs, DJ booth), 1
  chair box stacked plastic chairs par (lagbhag sahi).
- Marunuma t000: **0 table boxes** (tasdeeq — ulti kursiyan
  tabletop chhupa deti hain). 1 sahi person (staff).

## Latency (is VM ki CPU par, mean per frame)

| Method | Marunuma | Lyn's | Supladoz |
|---|---|---|---|
| 512 | 323 ms (3.1 fps) | 283 ms (3.5 fps) | 459 ms (2.2 fps) |
| Sliced 2x2 | 478 ms (2.1 fps) | 674 ms (1.5 fps) | **2808 ms (0.36 fps)** |

- 512 budget ke andar hai (1 fps) — lekin tables 0 hain to faida
  nahi.
- Sliced Supladoz par **budget se bahar + ghair-mustaqil**: median
  2052 ms, max 32.4 s (ek frame). Wajah: bheed wale frames par
  decode/NMS par hazaaron candidates + us waqt R3 long capture
  (ffmpeg) bhi chal raha tha (CPU contention). Marunuma/Lyn's par
  sliced budget ke andar hai, lekin wahan bhi tables 0 hain.

## Ye kyun hua — model 320 par "scale-locked" hai

- train.py: `REG_RANGES = ((0, 64), (64, 128), (128, 10000))` —
  FPN levels ne 320-pixel training par scale-specific shakal
  seekhi hai. Input badalne se har cheez 1.6x (512) ya tile
  stretch se alag scale par aa jati hai, aur table class — jo 320
  par bhi mushkil se 0.37–0.43 score deti thi — threshold se neeche
  gir jati hai. Person class mazboot hai (zyada data), is liye wo
  bach jati hai; chairs bhi 512 par khatam ho jati hain (9).
- **Control check (harness ki tasdeeq):** isi script se 320 par
  Supladoz t000 chalaya to 2 sahi tables 0.375/0.337 + DJ-booth FP
  0.271 mile — retest jaisa natija. Matlab 512/sliced ka 0 koi
  code bug nahi, model ka asal rawaiya hai. (Chhota farq —
  retest me 0.40 likha tha — torch thread nondeterminism hai.)
- Slicing run 2 par bhi tables par fail hui thi (4/4 FP) — run-3
  model se bhi fail hai. Tables ka masla size nahi, scale +
  domain hai.

## Faisla: kaunsa method istemal karein?

**Koi nahi.** Dono 320 full-frame baseline se buray hain:
512 tables ko poori tarah maar deta hai, slicing sirf counter FP
wapas lati hai aur Supladoz par latency budget tor deti hai.
**320 full-frame hi behtareen inference setting hai** (2 sahi
tables + sahi FREE verdicts).

**Door ki tables ka hal inference trick nahi hai.** Agle options
(faisla parent/Zain ka):
1. **Retrain (run 4):** multi-scale training (320/416/512 mix) ya
   512-native training + door ki tables ka zyada data (Supladoz
   long-clip frames, wahi camera) — tab hi bara input kaam karega.
2. **Per-camera fixed crop:** camera fixed hota hai — dining area
   ka crop (native resolution) full-frame ki jagah istemal karo.
   Ye test nahi hua; 320-training ke scale se match karna parega.
3. 416 input (beech ka size) test nahi hua — 512 ke mukammal
   collapse ko dekh kar umeed kam hai, lekin sasta test hai.

## Files (isi dir me)

- `inference_512_slice.py` — dono methods ka script
- `inference_512_slice_results.json` — per-frame numbers + latency
- `annotated-512/`, `annotated-sliced/` — 9 + 9 annotated frames
- `demo/` (is test ke 3 saboot frames):
  - `demo_512_supladoz_tables_lost.jpg` — 512 par kaam karne wali
    2 tables gayab
  - `demo_sliced_lyns_counter_FP.jpg` — slicing par bhi counter FP
  - `demo_sliced_supladoz_tables_lost.jpg` — tiles me foreground
    tables miss
