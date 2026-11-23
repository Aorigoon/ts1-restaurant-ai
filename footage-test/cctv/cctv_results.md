# TS1 run 2 — public CCTV/webcam test + threshold 0.2 retest

**Date:** 2026-11-15 · **Model:** `kaggle-run2/checkpoints-v2/best.pt`
(epoch 14, val mAP@0.5 0.282; person 0.496, table 0.285, chair 0.066) ·
**Sampling:** 1 frame/second · **Occupancy rule:** table box 25% expand,
koi person box chhoo jaye → OCCUPIED warna EMPTY ·
**Script:** `cctv_test.py` (helpers `../footage_test.py` se reuse) ·
**Method:** decode 0.05 par ek dafa, phir 0.3 aur 0.2 dono par filter —
dono thresholds ke numbers ek hi decode se hain.

## Headline — imaandaar natija

**CCTV par table detection "behtar" nahi hui — kyun ke test karne ko
tables thi hi nahi.** 3 public webcam clips (180 frames) me 0.3 aur 0.2
dono par **0 tables** mili — par wajah model nahi, camera angles hain:
ye webcams streets aur bay dikhati hain, restaurant terraces nahi
(frames dekh kar confirm kiya; details `clips.md` me). Achi khabar:
**180 CCTV frames me ek bhi table false positive nahi** — street scenes
par model tables hallucinate nahi karta (max table score sirf 0.155).

**Asli khabar 0.2 retest se hai (purane clips, jin me tables hain):**
0.3 par 0 tables thi, **0.2 par 6 table detections — jin me 5 TRUE
positives hain (3 alag tables), 1 false positive.** Occupancy rule
pehli dafa real footage par chala: **6 verdicts, 4 sahi** (3 EMPTY sahi
+ 1 OCCUPIED sahi), 2 ghalat. Par 0.2 ki keemat bhi hai: person count
2.6x ho gaya (291 → 751) — zyada tar bethay/chhote log pakre, par
false positives bhi barhe (gaari par person, pole+anchor par person).

## CCTV clips — per-clip numbers (180 frames)

| Clip | Frames | Tables @0.3 | Tables @0.2 | Persons @0.3 | Persons @0.2 | Chairs @0.3 | Chairs @0.2 | Max table score* | Max chair score* |
|---|---|---|---|---|---|---|---|---|---|
| keywest_la_trattoria.mp4 | 60 | 0 | 0 | 43 | 161 | 0 | 0 | 0.000 | 0.091 |
| bourbon_st_cats_meow.mp4 | 60 | 0 | 0 | 21 | 51 | 0 | 0 | 0.107 | 0.124 |
| mersea_restaurant_sf.mp4 | 60 | 0 | 0 | 2† | 28† | 0 | 1† | 0.155 | 0.214 |
| **Total** | **180** | **0** | **0** | **66** | **240** | **0** | **1** | — | — |

\* Max score decode threshold 0.05 par (diagnostic). Key West me table
candidate 0.05 se upar ek bhi nahi aaya — model ko wahan table ka
koi ishara hi nahi mila (vendor stall ki table bhi nahi).

† Mersea me koi log/tables hain hi nahi (bay view) — is liye iske
saare detections false positives hain: @0.3 wale 2 persons ek hi static
cheez hain (wooden pole + anchor sculpture, score 0.38, t=11 aur t=32
dono par — `verify_mersea_t011s_th03.jpg` dekho). @0.2 wale 28 persons
rocks/waves/pole par hain.

## Purane clips — threshold 0.2 retest (197 frames)

0.3 wale numbers pehle se `../results.json` me hain (dobara nahi chalaye
— isi run me decode se confirm bhi ho gaye, same counts).

| Clip | Frames | Tables @0.3 | Tables @0.2 | Persons @0.3 | Persons @0.2 | Chairs @0.3 | Chairs @0.2 | Max table score |
|---|---|---|---|---|---|---|---|---|
| nyc_outdoor_dining_street_1.mp4 | 60 | 0 | 1 | 94 | 247 | 0 | 8 | 0.214 |
| nyc_outdoor_dining_street_2.mp4 | 60 | 0 | 0 | 144 | 361 | 0 | 3 | 0.176 |
| nyc_outdoor_dining_closeup.mp4 | 32 | 0 | 2 | 38 | 98 | 0 | 5 | 0.219 |
| la_empty_patio_tables.mp4 | 45 | 0 | 3 | 15 | 45 | 0 | 20 | 0.256 |
| **Total** | **197** | **0** | **6** | **291** | **751** | **0** | **36** | — |

## 0.2 wali 6 tables — aankh se verification (sab check ki)

| Frame | Score | Verdict | Sahi ya ghalat? |
|---|---|---|---|
| LA patio t=15 | 0.24 | EMPTY | ✅ TRUE — bari gol patio table, khaali sahi |
| LA patio t=16 | 0.25 | EMPTY | ✅ TRUE — wahi table, stable (3 s tak) |
| LA patio t=17 | ~0.2–0.25 | OCCUPIED | ⚠️ Table TRUE, verdict GHALAT — ek false-positive person box ne OCCUPIED kar diya (patio khaali hai) |
| NYC street_1 t=33 | 0.23 | EMPTY | ✅ TRUE — white-tablecloth table, koi diner nahi |
| NYC closeup t=1 | 0.22 | OCCUPIED | ✅ TRUE — diners wali table, box loose hai (diners + table cover karta hai) |
| NYC closeup t=12 | 0.20 | OCCUPIED | ❌ FALSE POSITIVE — khaali footpath par box, wahan table nahi hai |

**Kul:** 6 detections = 5 true (3 alag tables) + 1 false. Occupancy:
4 sahi / 2 ghalat. Boxes loose hain (table se bahar nikalte hain) par
object sahi hai. Chairs @0.2 (36) alag se verify nahi ki — ek check ki
hui chair (closeup t=12, 0.20) false positive thi (aadmi ke sar par box).

## 0.2 threshold se kya badla

- **Tables:** 0 → 6 (5 true). Threshold 0.2 table class ko "zinda"
  karta hai — par sirf wo tables jo bari/saaf nazar aati hain (LA gol
  table, street_1 white-cloth table). Chhoti/door tables abhi bhi miss
  hain (street_2 me 0 tables, wahan bhi dining thi).
- **Persons:** 2.6x (291 → 751 purane clips; CCTV 66 → 240). Faida:
  bethay hue diners aur chhote log pakre jate hain (street_1 t=33 par
  0.2 ne 5 persons diye jin me bethay diners bhi hain). Nuqsaan: false
  positives barhte hain — gaari par person box (street_1 t=33, 0.27),
  pole+anchor par person (Mersea), rocks/waves par persons.
- **Chairs:** 0 → 36 purane clips me. Verify nahi hui; kam se kam ek
  FP hai. LA patio ki 20 chairs (khaali patio me asal chairs hain)
  plausibly zyada tar sahi hain, par claim nahi kar sakta.
- **Occupancy rule pehli dafa real footage par chala** — 4/6 verdicts
  sahi. Rule kaam karta hai jab table + person boxes sahi hon; uski
  ghaltiyan person FP se aati hain, rule se nahi.

## CCTV views pehle wale clips se mukhtalif kyun hain

1. **Tables frame me nahi hain.** Public webcams tourism ke liye
   lagti hain — streets, crossings, bay. Restaurant apna patio camera
   par nahi dikhata (Mersea ka patio camera ke peeche hai). Is liye
   CCTV test table detection ko prove/disprove nahi kar sakta — sirf
   ye batata hai ke street scenes par table FP nahi aate.
2. **Angle elevated + wide hai.** Log chhote nazar aate hain
   (Key West t=20 frame me ~15 pedestrians saaf nazar aate hain, @0.3
   par **0 boxes**). 320×320 resize par door ke log chand pixels ke
   reh jate hain. Pehle wale clips street-level + kareeb se the, is
   liye person detection wahan behtar thi.
3. **Fixed camera, static scene.** 60 s tak wahi view — har frame
   taqreeban same hai. FP bhi repeat hote hain (Mersea pole+anchor
   har kuch frames baad phir person ban jata hai — flicker).
4. **Quality/compression.** YouTube live recompression + 720p par
   chhoti cheezein (door balcony tables) aur bhi mushkil ho jati hain.

## Files

- `cctv_test.py` — dual-threshold test (footage_test.py reuse)
- `cctv_results.json` — per-clip + per-frame numbers + `verification`
  block (har 0.2 table ka TP/FP label)
- `clips.md` — clip sources, capture times, kya nahi mila
- `clips/*.mp4` — 3 CCTV clips (60 s each, 720p)
- `annotated/` — 9 CCTV frames @0.3 (har clip se t=0/20/40) + 7
  verify frames (6 tables @0.2 + Mersea FP)
