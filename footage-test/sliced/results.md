# TS1 run 2 (best.pt) — SLICED inference test (SAHI-style), no training

**Date:** 2026-11-16 · **Model:** best.pt (ep14, val mAP@0.5 0.282) ·
**Method:** 1280×720 frame ko overlapping crops me kaata (2×2 aur 3×3,
20% overlap), har crop par model chalaya, boxes ko full-frame coords me
wapas map kiya, crops ke beech NMS (IoU 0.5) se merge kiya. Slice ke
andar kaate hue (cut) boxes drop kiye — overlapping neighbour slice un
objects ko poora dekhta hai. Decode 0.05 par, filter 0.3/0.2 par.
**Rule:** table OCCUPIED agar koi person box table ke 25%-expanded box
se takraye, warna EMPTY.
**Clips:** ../live-restaurant/clips/ (3× 60 s, test-only — no training,
no redistribution).

## Headline (imaandaar)

**Slicing ne table scores dugne kiye, lekin ek bhi kaam ki table
detection nahi di: 10-frame sample (30 frames, dono grids) me 3×3 par
4 "tables" @0.2 mili — aankh se check kiya to 4/4 FALSE POSITIVE nikli
(1 food-counter FP, 3 ek hi giant cluster box). 2×2 par 0 tables.
Asli per-table detections: 0.** Is liye full 60-frame run nahi chalaya —
wo sirf inhi FPs ko zarb deta (neeche faisla dekho).

Slicing se masla sirf resolution ka nahi nikla: chhoti plastic/metal
tables aur table-clusters is model ko COCO dining table lagti hi nahi,
chahe pixels 2–3x mil jayen. **Wide-view ka ilaaj slicing nahi — run 3
(wide-view / small-table data) hi chahiye.**

## Sample results (10 frames/stream, t=0,6,…,54)

| Grid | Stream | Tables @0.3 | Tables @0.2 | Max table score | Persons @0.2 | Chairs @0.2 | Verdicts (occ/empty) |
|---|---|---|---|---|---|---|---|
| 2×2 | Marunuma, Japan | 0 | 0 | 0.118 | 9 | 10 | 0 / 0 |
| 2×2 | Lyn's, Davao | 0 | 0 | 0.167 | 49 | 4 | 0 / 0 |
| 2×2 | Supladoz, Davao | 0 | 0 | 0.172 | 78 | 57 | 0 / 0 |
| **2×2 total** | | **0** | **0** | **0.172** | **136** | **71** | **0 / 0** |
| 3×3 | Marunuma, Japan | 0 | 0 | 0.121 | 28 | 38 | 0 / 0 |
| 3×3 | Lyn's, Davao | 0 | 1† | 0.238 | 61 | 15 | 1 / 0 |
| 3×3 | Supladoz, Davao | 0 | 3† | 0.251 | 103 | 57 | 3 / 0 |
| **3×3 total** | | **0** | **4†** | **0.251** | **192** | **110** | **4 / 0** |

† Sab 4 "tables" aankh se FALSE POSITIVE nikli (neeche verification).
Full-frame baseline (180 frames): 0 tables @0.2, max score 0.076–0.121.

## Eye-verification — 4/4 detections ghalat hain

| Detection | Kya hai asal me |
|---|---|
| Lyn's t=36, table OCCUPIED 0.24 | **Food counter** (rice cookers) par box — dining table hai hi nahi. OCCUPIED verdict bhi ghalat: paas wala person counter ke peeche khari staff hai, diner nahi. Asal green plastic tables (right side) aur peeche khaane wale aadmi ki table — dono miss. |
| Supladoz t=0/12/36, table OCCUPIED 0.23–0.25 | **Ek hi giant box** (~470×255 px) jo hall ke beech ke ~15 chhoti tables + laal kursiyon ke cluster ko gher leta hai. Ek table nahi, poora group hai — per-table verdict ke liye bekaar. Hall khaali hai, OCCUPIED verdict stacked kursiyon par aaye person FPs ki wajah se ulta hai. Teeno frames me taqreeban wahi box (stable FP). |

Key frames: `annotated/lyns_food_haus_davao_g3x3_t036s_th02.jpg` (counter
FP) · `annotated/supladoz_restobar_davao_g3x3_t012s_th02.jpg` (cluster
FP) · `annotated/supladoz_restobar_davao_g3x3_t000s_th02.jpg` (wahi
cluster FP, t=0).

## Secondary finding — slicing CHAIRS par kaam karti hai

3×3 sample me **110 chairs @0.2** mili (30 frames) — full-frame test me
poore 180 frames me sirf 1 chair mili thi. Aankh se check kiya to kayi
sahi hain (Supladoz ki brown plastic chairs, 0.26–0.29). Matlab: chair
class ka masla ziada tar size ka tha (slicing se theek hua), table class
ka masla shakal/domain ka hai (slicing se theek nahi hua). Persons bhi
barhe (192 @0.2) lekin kayi FPs hain (fan, speakers, stacked chairs).

## Latency — 1 fps budget (1000 ms/frame) me nahi aata

Bench frame: Lyn's t=0 (tables + log nazar aate hain). Shared VM CPU.

| Engine | Grid | Mean | Median | Budget me? |
|---|---|---|---|---|
| PyTorch | 2×2 | 1331 ms | 849 ms | Borderline (mean over, median under) |
| PyTorch | 3×3 | 4402 ms | 4099 ms | **Nahi — ~4.4x over** |
| ONNX | 2×2 | 1540 ms | 1403 ms | Nahi (mean over) |
| ONNX | 3×3 | 3990 ms | 4050 ms | **Nahi — ~4x over** |

ONNX single-forward par tez hai (~125 ms vs ~188 ms) lekin sliced
inference me koi fayda nahi — per-slice preprocess + decode (0.05 par
hundreds of candidates ka NMS) + merge overhead dominate karta hai, aur
shared-CPU variance bari hai (PyTorch 2×2: min 720 ms, max 3929 ms).
ONNX == PyTorch verify kiya: Lyn's t=36 3×3 par dono ne bilkul wahi
detections di (169 boxes, 1 table @0.2, max 0.238).

**Note:** 3×3 latency akele hi is grid ko product se bahar kar deti hai,
chahe detections sahi bhi hoti. 2×2 bhi budget me yaqeen se nahi aata.

## Faisla — full run kyun nahi chalaya

Task ke mutabiq: sample me tables nazar aati to full 60-frame run behtar
grid par chalana tha, 0 hoti to rokna tha. Sample me **numerically 4
tables mili lekin aankh se 0 TRUE** — substance me sample 0 hai. Full
run (~25 min CPU) sirf wahi FPs dohrata: Supladoz cluster box teeno
sample times par stable hai, Lyn's counter FP scene-dependent hai,
Marunuma me kuch bhi nahi (max 0.12). Is liye sample par rok kar report
ki — poora run zaya karna nahi tha.

## Imaandaar jaiza

- **Slicing wide-view ka ilaaj nahi hai is model ke liye.** Scores barhe
  (0.12 → 0.25) lekin detections kaam ki nahi — model ko chhoti
  plastic/metal tables aur clusters COCO dining table nahi lagti.
- **Run 3 hi asal rasta hai:** OID V7 + Roboflow data me wide-view /
  small-table images numayan honi chahiye; input 320 se 512 karna bhi
  sochna chahiye (model chhota hai, speed ki gunjaish hai).
- **Slicing run-3 model par dobara test karne laiq hai** — jis model ne
  chhoti tables seekh li hon, us par slicing + temporal smoothing
  wide-view accuracy barha sakti hai. Tab 2×2 grid + ONNX + GPU par
  latency bhi budget me aa sakti hai (is CPU par nahi).
- Chair detection slicing se behtar hui — run 3 me chair class ke liye
  ye ek bonus signal hai.

## Files

- [sliced_test.py](sliced_test.py) — script (`--frames sample|full`,
  `--grids 2,3`, `--engine pytorch|onnx|both`)
- [results.json](results.json) — final (sample runs + totals +
  verification + latency + conclusion)
- [results_sample.json](results_sample.json) — raw sample run
- [annotated/](annotated/) — 18 frames (har stream se 3 per grid @0.2)
