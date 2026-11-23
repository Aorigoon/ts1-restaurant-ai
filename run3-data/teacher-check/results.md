# TS1 Teacher Capability Check — Grounding DINO (Swin-T) on wide-view restaurant footage

## VERDICT: GO (conditional) — teacher CAN see wide-view tables

Grounding DINO dekh sakta hai jo hamara model nahi dekh sakta: **teeno wide-view
live streams par asli tables mili** (hamara model: 0 tables, 180 frames).
Lekin labels saaf nahi hain — **human verification LAZMI hai** (neeche wajah),
aur labeling run GPU par karni paregi (VM CPU par na-mumkin slow hai).

| Stream (wide view) | Tables nazar (aankh se) | Teacher @0.2 (unique/frame) | Recall (andaza) | Precision (andaza) |
|---|---|---|---|---|
| Marunuma, Japan (~48 tables) | ~48 | ~11 | ~25% | high (~90%) |
| Supladoz, Davao (~35 tables) | ~35 | ~54 | ~70–85% | ~60–70% |
| Lyn's, Davao (~6 tables) | ~6 | ~10 | ~70% | ~50% |
| Close-ups (sanity) | 1–2/frame | 1–8 | high | high |

Recall/precision andaze hain — annotated frames aankh se check karke lagaye gaye.

## Setup

- **Model:** IDEA-Research/grounding-dino-tiny (Swin-T, ~172M params, Apache-2.0
  code + weights) via HuggingFace transformers 5.23.0 native implementation.
  Official repo ke compiled CUDA ops ki zaroorat nahi pari. **No YOLO anywhere.**
- **Hardware:** VM CPU-only (shared, heavily contended — film renders chal rahe the).
- **Frames:** 20 total — har live stream se 5 (t=0,15,30,45,55) + 5 close-up sanity
  frames (jahan hamara model @0.2 par tables pakar chuka tha).
- **Method note:** CPU par ek pass ~90s leta tha, is liye har frame par EK combined
  pass chalaya: `dining table . restaurant table . table . chair . person`
  (4 alag prompts = ~70 min hota). Post-process threshold 0.10, analysis cutoffs
  0.2 / 0.25 / 0.3. Table boxes ko IoU>0.5 par dedupe kiya (table phrases overlap
  karte hain).

## Numbers (teacher vs hamara model)

| Stream | Teacher tables @0.2 (5 frames, unique) | Teacher max score | Hamara model @0.2 (180 frames) |
|---|---|---|---|
| Marunuma | 57 (8–14/frame) | 0.325 | 0 (max 0.121) |
| Lyn's | 49 (8–12/frame) | 0.518 | 0 (max 0.106) |
| Supladoz | 272 (52–55/frame) | 0.460 | 0 (max 0.076) |
| Close-ups (5 frames) | 17 unique | 0.689 | 6 (5 true) |

- **Chairs:** teacher ne wide view par bhi chairs pakri (Marunuma ~58 @0.2 / 5 frames,
  Supladoz ~184) — hamara model chair recall ~2% tha.
- **Persons:** combined run me `person` label kabhi nahi aaya — wajah mili:
  transformers me aakhri phrase ko trailing ` . ` chahiye hota hai, warna uska
  label span drop ho jata hai. Alag se verify kiya (`person .` prompt, 3 frames):
  Lyn's 15 boxes max 0.773 (6 ≥0.25), closeup diner 14 boxes max 0.695 (5 ≥0.25),
  Marunuma 14 boxes max 0.721 (2 ≥0.25). **Teacher persons achhi tarah dekhta hai.**
  Labeling pipeline me har class alag pass me chalani hai, trailing ` . ` ke saath.

## Aankh se verification (annotated frames khud dekhe)

- **Marunuma t=30:** ~11 boxes, taqreeban sab asli tables par (upturned chairs wali
  tables). Precision high, lekin door/chhoti tables miss — recall ~25%.
  `marunuma_t030s_ann.jpg`
- **Supladoz t=0:** darjanon boxes, zyada tar asli tables par (white/red/orange
  plastic tables). FPs bhi hain: DJ booth par giant `table 0.33` box, fan par
  `mixed 0.35`, stacked chairs par kuch boxes. Kai tables par 2 overlapping boxes
  (dedupe IoU 0.5 se neeche). `supladoz_t000s_ann.jpg`
- **Lyn's t=0:** asli dining tables mili (right side green tables, bottom-right white
  table) — lekin **sab se zyada score wala box (0.52) food counter par FP hai**
  (rice cookers), display case par bhi FP. `lyns_t000s_ann.jpg`
- **LA t=15 (sanity):** `table 0.69` — gol patio table par tight sahi box.
  (Hamara model: 0.24.) `la_closeup_t015s_ann.jpg`
- **Closeup diner t=1:** dono diner tables sahi (0.40, 0.29) + chair 0.34 sahi;
  ek chhota FP (yellow crate). `closeup_diner_t001s_ann.jpg`

## Sab se ahem caveat — threshold se safai NAHI hogi

True table scores (0.20–0.46) aur FP scores overlap karte hain — Lyn's ka counter
FP **0.52** hai, jo kisi bhi asli table se zyada hai. Is liye score threshold se
labels saaf nahi kiye ja sakte. **Har labeled frame ka human check zaroori hai**
(kam se kam sample + FP patterns: counters, booths, fans, stacked chairs).
Doosra caveat: Marunuma jaisi dense scenes me recall ~25% hai — bina label wali
asli tables training me "negative" ban jati hain (student unhe detect karne par
penalty khata hai). Ilaaj: slicing + teacher (crops par recall barhega) aur
kam threshold + verification.

## Prompt comparison (limited)

Combined run se teeno table prompts alag nahi kiye ja sakte (labels collapse ho
jate hain: `dining table restaurant table table`). Ek frame par alag passes ka
datapoint (Marunuma t=0, threshold 0.10): `dining table` 8 boxes max 0.193;
`restaurant table` 6 boxes max 0.148; `table` 4 boxes max 0.131. Sirf n=1 frame —
kamzor saboot, lekin `dining table` behtareen single prompt lagta hai.
Labeling me `dining table .` alag pass me chalana hai (trailing separator ke saath).

## Latency — VM CPU par labeling NA-MUMKIN

- Mean **90.7s / pass** (median 84.7s, min 50.9s, max 158.4s), n=20. Ye zyada tar
  CPU contention hai (film renders), lekin phir bhi: 500 frames × 3 class-passes
  ≈ **37 ghante** VM CPU par. **Labeling Kaggle T4 GPU par karni hai:**
  Grounding DINO-T ~0.3–0.5s/frame → 500 frames × 3 passes ≈ 10–15 min GPU
  (~0.3–0.5h quota). Training ko waise bhi Saturday reset chahiye (quota ~2h,
  training ~2.6h), to labeling ka ~0.5h quota ke andar aata hai.

## GO-path: labeling plan

1. **Streams:** Marunuma + Supladoz + Lyn's (pehle se captured 60s clips) + **dinner
   rush me dobara capture** (abhi off-hours the — occupied tables sirf 1 thi;
   occupancy ke liye bhari restaurant chahiye). Mazeed 2–3 live restaurant streams
   bhi dhoondo (indoor, wide corner view).
2. **Frames:** har stream se ~100–200 frames (1 fps se kam — har 3–5s ek frame,
   static camera hai to zyada frames duplicate honge). Target: **500–800 frames** total.
3. **Teacher run (Kaggle T4):** alag passes — `dining table .`, `chair .`,
   `person .` (trailing separator LAZMI). Threshold 0.15–0.20 (recall ke liye),
   phir human verification. Dense scenes (Marunuma) par **slicing + teacher**
   (2×2 crops) recall barhane ke liye.
4. **Human verification:** har frame ka annotated preview dekh kar FP boxes hatana
   (counters/booths/fans/stacked chairs) — ye sab se mehnat wala hissa hai.
   Sample-check kaafi nahi (FP scores true se zyada hain).
5. **Mix:** teacher labels (target domain) + COCO (person/chair mazboot) + Roboflow
   sets (Omran occupied/not_occupied + TableMate — connector se downloads chal
   rahe hain, CC BY 4.0) + targeted OID subset (optional, sirf Kitchen/dining
   table + Coffee table). Sab COCO format me, train.py ke layout par.
6. **Training:** run 3, Saturday reset ke baad (ya 2nd account), ~2.6h GPU.
   Input 320 → 512 par ghaur (wide-view chhoti tables ke liye).

## Files

- `teacher_check.py` — main check script (combined prompt)
- `person_check.py` — person-phrase verification (trailing separator)
- `analyze.py` — analysis + annotation (substring label matching, IoU dedupe)
- `results_raw.json` — raw detections (sab boxes/scores/labels, threshold 0.10)
- `results.json` — per-frame + per-stream analysis (cutoffs 0.2/0.25/0.3)
- `results.md` — ye file
- `frames/` — 20 raw frames · `annotated/` — 20 annotated frames
- `run1.log` (pehla run — transformers 5.x API fix se pehle fail hua),
  `run2.log` (mukammal run)

## Methodology notes (doosron ke liye)

- transformers 5.x me `post_process_grounded_object_detection` ka argument
  `box_threshold` nahi, `threshold` hai.
- Combined multi-phrase prompts me overlapping phrases ke labels concatenate ho
  jate hain — per-phrase comparison ke liye alag passes chahiye.
- Aakhri phrase ko trailing ` . ` do, warna uska label drop ho sakta hai.
