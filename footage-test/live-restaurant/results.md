# TS1 run 2 (best.pt) — REAL restaurant interior live-stream test

**Date:** 2026-11-16 · **Model:** best.pt (ep14, val mAP@0.5 0.282) ·
**Method:** 1 fps, decode at 0.05, filter to thresholds 0.3 and 0.2.
**Rule:** table OCCUPIED agar koi person box table ke 25%-expanded box se
takraye, warna EMPTY. Chair-level association secondary note hai (chair
recall ~2% — verdict us par nahi tikaya).

Teeno streams capture ke waqt **LIVE** verify hue (yt-dlp `is_live=True`).
Sources + license notes: [streams.md](streams.md). Ye footage SIRF
TESTING ke liye hai — no training, no redistribution.

## Headline (imaandaar)

**Wide corner-view indoor footage par table detection close-up se bhi
bura hai: 180 frames me 0 tables — 0.2 threshold par bhi.** Table scores
0.2 ke qareeb bhi nahi aaye (max 0.08–0.12; outdoor close-up clips par
0.2 par 6 tables mili thi, scores 0.20–0.25). **Per-table verdict ek bhi
nahi bana — occupancy rule kabhi chala hi nahi.** Product goal (har table
khali ya bhari) is model se wide view par measure hi nahi ho sakta.

## Per-stream results (60 frames each, 1 fps)

| Stream | Tables nazar (aankh se) | Tables @0.3 | Tables @0.2 | Max table score | Persons @0.3 | Persons @0.2 | Chairs @0.2 | Verdicts (occ/empty) |
|---|---|---|---|---|---|---|---|---|
| Marunuma, Japan (dining hall) | ~48 | 0 | 0 | 0.121 | 3 | 8 | 1 | 0 / 0 |
| Lyn's Food Haus, Davao (eatery) | ~6 | 0 | 0 | 0.106 | 136 | 287 | 0 | 0 / 0 |
| Supladoz Restobar, Davao (club hall) | ~35 | 0 | 0 | 0.076 | 14† | 100† | 0 | 0 / 0 |
| **Total** | **~89** | **0** | **0** | — | **153** | **395** | **1** | **0 / 0** |

† Supladoz me 0 asal log hain — sab person detections FALSE POSITIVES
hain (neeche dekho).

## Ground truth (aankh se) vs model

| Stream | Asal occupied tables | Asal empty tables | Model ne kya kaha |
|---|---|---|---|
| Marunuma | 0 (1 staff, kisi table par baitha nahi) | ~48 | 0 tables — kuch nahi keh saka |
| Lyn's | 1 (aadmi peeche wali table par kha raha hai) | ~5 | 0 tables — wo 1 occupied table bhi miss |
| Supladoz | 0 (hall me koi nahi) | ~35 | 0 tables — kuch nahi keh saka |

## Aankh se check (9 annotated frames dekhe)

- **Marunuma t=20 @0.3: ZERO boxes** — ~48 tables + 1 staff shakhs
  nazar aate hain, model ne kuch nahi pakra. Tables door/chhoti hain aur
  un par kursiyan ulti rakhi hui hain (cleaning time) — tabletop nazar
  hi nahi aata.
- **Lyn's t=20 @0.3: 2 sahi person boxes** (counter wali aurat 0.39,
  striped-shirt aadmi 0.63). Lekin: jhuki hui aurat (foreground, bari)
  miss, baitha hua diner (peeche wali table) miss, **0 tables** — green
  plastic tables + foreground white table sab miss. Food counter par
  table ka FP nahi aaya (achha).
- **Supladoz t=0 @0.3: person FP** — laal "person 0.31" box stacked
  laal plastic kursiyon par hai. Hall me koi shakhs nahi hai; 14
  persons @0.3 (100 @0.2) sab isi tarah ke FPs hain. t=20/t=40 frames
  par koi box nahi.
- **Chairs:** poore test me sirf 1 chair @0.2 (Marunuma) — chair
  detection wide view par bhi ~0 hai.

## Wide view close-up se bura kyun hai

1. **Chhoti tables (sab se bari wajah):** model poora 1280×720 frame
   320×320 par resize karta hai. Wide corner view me door wali table
   original me ~40×30 px hoti hai → model input me ~10×8 px. FCOS head
   ke sab se bareek level (stride 8) par ye ~1 cell hai — model ke liye
   table hai hi nahi. Close-up clips me tables frame ka bara hissa
   hoti hain, is liye 0.2 par nazar aa gayi thi.
2. **Table ki qism mukhtalif:** chhoti plastic/metal tables (patli
   taangein, chamkeeli top) COCO ki lakri wali dining tables jaisi nahi
   lagti. Lyn's ki qareebi tables bhi max 0.106 par rahi — sirf size ka
   masla nahi, shakal ka bhi hai.
3. **Occlusion:** Marunuma me har table par kursiyan ulti rakhi hain —
   tabletop chhupa hua hai.
4. **Roshni:** Supladoz hall andhera hai, tables door + chhoti.

Threshold 0.2 karne se kuch nahi badla (max scores 0.08–0.12) — ye
threshold ka masla nahi, detection ka masla hai. Threshold aur neeche
karne se sirf FPs barhenge (Supladoz me @0.2 persons 100 ho gaye).

## Person detection (secondary)

- Qareebi/clear log: kaam karta hai (Lyn's 136 @0.3, staff sahi pakre).
- Door/chhote ya jhuke/baithe log: miss hota hai (Marunuma staff 3/60
  frames; Lyn's ka baitha diner + jhuki aurat miss).
- Stacked kursiyan / khambe jaisi cheezein person FP deti hain
  (Supladoz, pehle Mersea me pole+anchor bhi).

## Agle qadam (tajweez — faisla parent/Zain ka)

1. **Sliced inference (SAHI-style) — bina training ke, CPU par test ho
   sakta hai:** 1280×720 frame ko 2×2 ya 3×3 overlapping crops me kaato,
   har crop par model chalao (har table ko 2–3x zyada pixels milenge),
   boxes merge karo. Tables aankh se nazar aati hain — masla sirf
   resolution hai. Ye wide-view problem ka sab se seedha ilaaj ho sakta
   hai; isi footage par test karke pata chalega.
2. **Run 3 data:** OID V7 + Roboflow sets me wide-view / small-table
   images numayan honi chahiye; input resolution 320 se barhana (jaise
   512) bhi sochna chahiye — model chhota hai, speed ki gunjaish hai.
3. **Occupied-case ka test dinner rush me dobara capture karke hoga**
   (abhi off-hours the — sirf 1 occupied table thi).

## Files

- [streams.md](streams.md) — sources, live/recorded, license notes
- [results.json](results.json) — per-frame numbers + manual ground truth
- [live_restaurant_test.py](live_restaurant_test.py) — test script
- [clips/](clips/) — 3× 60 s captures (test-only, redistribute mat karo)
- [annotated/](annotated/) — 9 frames (har stream se 3 @0.3)
