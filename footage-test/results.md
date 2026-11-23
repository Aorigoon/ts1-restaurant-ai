# TS1 run 2 — real-footage test + speed check + ONNX export

**Date:** 2026-11-15 · **Model:** `kaggle-run2/checkpoints-v2/best.pt`
(epoch 14, best val mAP@0.5 = 0.282 — person 0.496, chair 0.066,
dining table 0.285) · **Threshold:** 0.3 · **Sampling:** 1 frame/second ·
**Script:** `footage_test.py` (venv: `~/workspace/restaurant-ai/.venv`)

## Headline — imaandaar natija

**Table khali/bhari wala kaam abhi real footage par NAHI chalta.**
197 sampled frames me **ek bhi table detect nahi hui** (threshold 0.3),
is liye occupancy rule kabhi chala hi nahi — koi khali/bhari faisla
hua hi nahi. Person detection kaam karta hai (khade/chalte log sahi
boxes ke saath), chair bhi zero hai. Ye pipeline ka bug nahi hai —
person boxes tight aur sahi hain; table/chair classes real footage
par itni kamzor hain ke unke scores 0.3 tak pahunche hi nahi.

## Per-clip results (threshold 0.3)

| Clip | Frames | Tables | Occupied | Empty | Persons | Chairs | Max table score* | Max chair score* |
|---|---|---|---|---|---|---|---|---|
| nyc_outdoor_dining_street_1.mp4 | 60 | 0 | 0 | 0 | 94 | 0 | 0.214 | 0.247 |
| nyc_outdoor_dining_street_2.mp4 | 60 | 0 | 0 | 0 | 144 | 0 | 0.176 | 0.261 |
| nyc_outdoor_dining_closeup.mp4 | 32 | 0 | 0 | 0 | 38 | 0 | 0.219 | 0.267 |
| la_empty_patio_tables.mp4 (control) | 45 | 0 | 0 | 0 | 15† | 0 | 0.256 | 0.253 |
| **Total** | **197** | **0** | **0** | **0** | **291** | **0** | — | — |

\* Max score dekha gaya decode threshold 0.05 par (diagnostic only —
official counts 0.3 par hain). Table/chair kabhi 0.27 se upar gaye hi nahi.

† LA clip ke 15 persons false positive NAHI hain — clip ke aakhri
7 second (t=38–44) me scene badal jata hai aur footpath par 2 asal log
khade hain (t=40 frame se verify kiya). Khali patio wale hisse
(t=0–37) me model ne sahi 0 persons diye.

## Aankh se check (annotated frames)

- **Person: kaam karta hai.** `nyc_outdoor_dining_street_1_t020s.jpg`
  me 2 tight, sahi boxes (0.59, 0.60) — khade/chalte log achhe se
  pakre jate hain. Baithe hue diners (occluded, chhote) aksar miss
  hote hain — street_1 t=20 par right side ke diners nazar aate hain
  par detect nahi hue.
- **Table: miss — saaf saboot.** `la_empty_patio_tables_t015s.jpg` me
  foreground me ek bari gol table poori nazar aa rahi hai, koi box nahi.
  Closeup t=10 me canopy ke neeche diners + table hain, koi box nahi
  (table planter ke peeche chhupi hui hai — mushkil case — par LA wali
  table aasan case thi aur wo bhi miss hui).
- **Chair: miss.** Street frames me safed kursi saaf nazar aati hain,
  ek bhi detect nahi hui — val mAP 0.066 wali kamzori real footage
  par aur bhi saaf hai.
- 197 me se 74 frames (38%) me 0.3 par koi detection hi nahi thi.

## Occupancy rule (code me maujood, real positives par untested)

Table box ko har taraf 25% expand karo; agar kisi person ka box us
expanded box ko chhoota hai → **OCCUPIED**, warna **EMPTY**.
(Baithe diner ka box table se overlap nahi karta, uske bilkul paas
hota hai — is liye expansion zaroori hai.) Tables mili hi nahi, is
liye ye rule abhi sirf code-review level par hai, field-proven nahi.

## Speed check — target 70–80 ms/frame (CPU par measure kiya)

| | Mean | Median | Min–Max | n |
|---|---|---|---|---|
| PyTorch forward (CPU) | 188.2 ms | 189.5 ms | 106–376 ms | 60 |
| PyTorch end-to-end (preprocess + forward + decode, CPU) | 248.6 ms | 208.4 ms | 116–487 ms | 60 |
| **ONNX forward (CPU)** | **125.3 ms** | **110.6 ms** | 25–205 ms | 60 |

- **Ye CPU numbers hain** (shared VM, 4 vCPU) — 70–80 ms target GPU
  ke liye tha, is liye seedha compare nahi banta. CPU par ONNX
  PyTorch se ~1.5x tez hai.
- **1 fps design ke liye ye kaafi hai:** 1 frame/second par real-time
  ke liye 1000 ms/frame ki gunjaish hai — 125–250 ms us se bahut neeche
  hai. 70–80 ms target asal me multi-camera throughput ke liye matter
  karta hai (100 cameras par har ms ka hisaab hai).
- Variance zyada hai (shared CPU throttle hota hai) — median mean se
  zyada bharosemand hai.

## ONNX export

- File: `ts1_run2_best.onnx` — **20.9 MB** (fp32, opset 17)
- Verified vs PyTorch: max abs error **3.36e-04** (tolerance 1e-3) —
  outputs match karte hain.
- Outputs: 9 tensors (cls/reg/ctr × 3 FPN levels) — decode abhi bhi
  `train.py` ke `decode_detections` se hota hai.

## Kya kaam karta hai / kya kamzor hai

**Kaam karta hai:** person detection (khade/chalte log), pipeline
end-to-end (video → 1 fps → detect → annotate), ONNX export + tez
inference, LA control case (khali patio me 0 false persons).

**Kamzor / fail:** dining table class real footage par (val mAP 0.285
bhi kam tha, outdoor patio tables COCO ke indoor tables se mukhtalif
hain — domain gap); chair class (val 0.066, footage par 0); baithe
hue/occluded diners miss hote hain; occupancy rule untested.

**Agla qadam (retraining authorized nahi — sirf tajweez):** table class
ko outdoor patio/cafe table data chahiye (COCO indoor bias hai), ya
threshold 0.2 ke aas-paas + temporal smoothing (1 fps par pichle
frames se vote). Bina is ke Phase 1 demo "table khali/bhari" nahi
dikha sakta — sirf person detection dikhaya ja sakta hai.

## Files

- `footage_test.py` — test + bench + ONNX export (train.py reuse karta hai)
- `results.json` — per-frame detections + per-clip stats + latency
- `ts1_run2_best.onnx` — exported model (20.9 MB)
- `annotated/` — 12 frames (har clip se 3)
