# TS1 Run 6 — P2 Level + Copy-Paste + Inference Filter (Child B report)

Date: 22 Nov 2026. Owner: Child B (model). CPU-only work — no GPU, no Kaggle calls.
Proven run-5 code (`train.py`, md5 `f0406180…`) NOT modified; all work is on
the copy `train6.py`. Run-5 retest files untouched.

## 1. P2 design

**Problem (run 5):** distant tables are ~16×13 px at 512 input — about 2 cells
on the stride-8 map — and the model had no stride-4 level. Live retest:
4–5/89 distant tables (~5%).

**Change:** the backbone already computes S2 (128 ch, stride 4, 128×128 at 512
input) but threw it away. Run 6 keeps it:

| Piece | Run 5 | Run 6 |
|---|---|---|
| Backbone returns | [C3, C4, C5] | [C2, C3, C4, C5] (`i >= 1` instead of `i >= 2`) |
| FPN | 3 laterals, in (256, 512, 1024) | 4 laterals, in (128, 256, 512, 1024); P2 = lateral(C2) + upsample(P3) |
| Head scales | 3 | 4 (`num_levels` default 3 → 4) |
| STRIDES | (8, 16, 32) | (4, 8, 16, 32) |
| REG_RANGES | ((0,64),(64,128),(128,∞)) | ((0,32),(32,64),(64,128),(128,∞)) |
| Locations/image @512 | 5,376 | 21,760 (P2 alone: 16,384) |
| Params | 5,227,211 | **5,391,308** (+164,097, +3.1%) |

**REG_RANGES justification.** FCOS assigns a location to a level when its
max(l,t,r,b) distance falls in that level's range. A distant table ~16 px
wide has max distance ~8 px from a near-centre location (at most ~16 px from
any inside location), so it lands in P2's (0, 32) band. The ranges follow run
5's own convention — upper bound = 8× stride (4→32, 8→64, 16→128, 32→∞) —
so each level keeps the same size-to-stride relationship run 5 used.

**3-level assumptions audit.** `fcos_loss`, `decode_detections`,
`evaluate_map`, `save_demo_frames` and `train()` are all level-generic
(they loop over `len(cls_out)` / index `model.STRIDES[lvl]` /
`model.REG_RANGES[lvl]`). The only hardcoded 3-level spots were the four
table rows above — all updated. Verified by grep: no remaining `num_levels=3`,
`(8, 16, 32)`, `(0, 64)` or `i >= 2` in `train6.py`.

**Checkpoint compat:** run-6 checkpoints will NOT load into run-5 code (and
vice versa) — strict `load_state_dict` fails on the extra FPN lateral/out +
4th scale. The run-6 retest script uses `train6.TableDetector`, so it is fine.

## 2. Smoke-test results (CPU, `.venv/bin/python run6/smoke_test6.py`)

All passed. Real data: run-5 teacher labels (2,613 frames, 34,881 boxes).

| Test | Result |
|---|---|
| (a) Forward @512 | Shapes correct per level: P2 cls (1,3,128,128), P3 (1,3,64,64), P4 (1,3,32,32), P5 (1,3,16,16); reg/ctr match. Params 5,391,308 |
| (d) P2 assignment, 16×13 px table | **12 positive locations on P2, 0 on P3/P4/P5** (run 5: ~2 cells on P3 only) |
| (e) Copy-paste OFF == run 5 | Same seed, same item: image, boxes, labels **byte-identical** to `train.py` dataset |
| (b) One training step (real frames, batch 2, copy-paste ON) | Loss **2.8560** (cls 1.1818, reg 0.9993, ctr 0.6749), finite |
| (c) 20-step mini-run | Loss 2.8560 → **1.8625**, monotonic-ish decrease, **no NaN, no shape errors** |
| (f) Decode + NMS, 4 levels (`run6/verify6.py`) | Runs cleanly; 100 detections/image (untrained weights fire everywhere — expected; NMS cap works) |

P2 is stable on CPU — no fallback to the run-5 architecture needed.

## 3. CPU timing (same synthetic batch, batch 2 @512, 5 timed steps + warmup)

| Metric | train.py (run 5) | train6.py (run 6) | Ratio |
|---|---|---|---|
| Forward @512, batch 1 (median, 10 iters) | 476.3 ms | 2,676.7 – 5,194.9 ms (2 runs) | **5.6× – 10.9×** |
| Train step @512, batch 2 (median, 5 iters) | 4.22 s | 30.40 – 32.70 s (2 runs) | **7.2× – 7.7×** |
| Peak RSS (batch-2 step) | 1,196 MB | 1,511 – 1,586 MB | +30% |

**Why the CPU ratio is NOT the GPU ratio.** The two train6 forward runs
swung 2.7 s → 5.2 s on this shared-CPU VM (1.5 shared vCPUs) — CPU timings
here are noisy (±2×) and the wide P2 maps (128×128×128 ch, 8 MB per feature
map) thrash the CPU cache, so the CPU is memory-bound, not compute-bound.
The transferable number is measured FLOPs (`run6/flops6.py`, hook-based
MAC counter, no timing involved):

| Forward @512 | Run 5 | Run 6 |
|---|---|---|
| Backbone | 3.81 GMACs | 3.81 GMACs (unchanged) |
| FPN | 1.03 GMACs | 3.71 GMACs |
| Head | 6.39 GMACs (57%) | 25.87 GMACs (77%) |
| **Total** | **11.23 GMACs** | **33.39 GMACs — ratio 2.97×** |

## 4. GPU estimate + fits-in-6h verdict

Baseline (run-5 kernel log, 14 epochs): **mean 15.89 min/epoch**
(ep0 17.0, ep1–13 15.5–16.1), 3,000 steps/epoch → **0.318 s/step** at
batch 16 on Kaggle T4.

- **FLOP-bound estimate:** 15.89 × 2.97 ≈ **47 min/epoch → 14 epochs ≈ 11.0 h.
  DOES NOT FIT in ~6 h GPU.** 10 epochs ≈ 7.9 h — still does not fit.
- **Headroom argument (why the real number is probably lower):** a run-5
  step does ~1.08 TFLOPs (fwd + bwd) in 0.318 s ≈ 3.4 TFLOPS effective,
  ~5% of the T4's ~65 TFLOPS fp16 peak. The run is overhead-bound (data
  loading, Python loss loop, optimizer, checkpointing — none of which
  scale with P2), so tripling FLOPs should NOT triple wall time.
  Realistic range: **1.5×–2.5× → 24–40 min/epoch → 14 ep ≈ 5.6–9.3 h,
  10 ep ≈ 4.0–6.6 h.** The low end fits; the high end does not.

**Verdict: CANNOT CONFIRM from CPU data alone.** The deciding measurement
is a short GPU probe — 20 steps on Kaggle (~3 min of GPU, not a full run)
to measure the real per-step time. Decide by probe result
(min/epoch = 50 × s/step, 3,000 steps/epoch):

| Probe s/step | min/epoch | Decision |
|---|---|---|
| ≤ 0.48 | ≤ 24 | Full P2, **14 ep ≈ 5.6 h** — fits |
| 0.48 – 0.64 | 24 – 32 | Full P2, **10 ep ≈ 4.0–5.3 h** — fits |
| > 0.64 | > 32 | P2-lite (below), 10 ep |

**P2-lite options** (FLOP-based estimates; the shared tower can't be
thinned globally, so these are P2-only towers — new code, not yet written):

| Option | Est. total | FLOP ratio | FLOP-bound min/ep | 10 ep |
|---|---|---|---|---|
| L1: P2-only 2-conv tower (vs 4) | 23.6 GMACs | 2.10× | 33.4 min | 5.6 h ✓ |
| L2: P2-only width-64 tower (4 convs @64ch) | ~18.8 GMACs | 1.67× | 26.5 min | 4.4 h ✓ |
| L3: full P2, fewer epochs only (10 ep) | 33.4 GMACs | 2.97× | 47.2 min | 7.9 h ✗ on FLOP bound |
| L4: full P2, train subset 48k → 32k | 33.4 GMACs | 2.97× | 31.5 min | 14 ep ≈ 7.3 h ✗ on FLOP bound |
| L2 + 10 ep (combined) | ~18.8 GMACs | 1.67× | 26.5 min | **4.4 h ✓ comfortably** |

Recommendation if the probe is slow: **L2 + 10 epochs** (fits even on the
pessimistic FLOP bound). L1 is the fallback if L2's narrower P2 tower is
judged too weak for the tiny-object job — but L1 only fits at 10 epochs.

**Memory note:** peak RSS +30% on CPU (batch 2). T4 has 16 GB; run 5 fit
easily at batch 16, so batch 16 should still fit, but if the probe OOMs,
drop to batch 12/8 (same total compute, slightly slower per epoch).

## 5. Inference latency impact

Run 5 on this VM's CPU: forward 420 ms mean (their bench; my bench 476 ms
median), end-to-end **545 ms** — inside the 1 fps budget. Run 6 forward on
the same CPU: **2.7–5.2 s** (noisy, see §3) → end-to-end would be ~3–5.5 s.
**If the app runs the full model on a similar CPU, P2 breaks the 1 fps
budget.** Caveats: a phone SoC + TFLite/ONNX + INT8 quantization behaves
differently — this needs an on-device measurement, not a VM verdict.
Mitigations if on-device is too slow: inference at 320 input (FLOPs ×0.39),
the P2-lite tower (§4), or INT8 quantization. This is a deployment risk to
track, not a reason to block training.

## 6. Copy-paste augmentation

In `CocoDetDataset` (`train6.py`), train-only, after flip + colour jitter,
before the clamp/drop step. Source = the image's own small table boxes
(class 2, longest side < 64 px at 512, shortest side ≥ 8 px). Each paste:
crop → shrink to 50–90% → random spot fully inside the image → skipped if
IoU > 0.3 vs any existing (or already pasted) box (up to 10 tries per crop).
Max 3 pastes/image. Toggle: `CFG["copy_paste"]` (default ON) /
`--no-copy-paste` (OFF reproduces run-5 augmentation exactly — verified
byte-identical, §2e). Pastes can land on odd context (wall/roof) — standard
copy-paste behaviour; the model learns small-table texture regardless.

Rendered samples (magenta = pasted box, eye-verified tight and correct):

- `run6/aug-samples/orig_1.jpg` / `aug_1.jpg` — 19 orig boxes, 2 pasted
- `run6/aug-samples/orig_2.jpg` / `aug_2.jpg` — 25 orig boxes, 3 pasted
- `run6/aug-samples/orig_3.jpg` / `aug_3.jpg` — 23 orig boxes, 2 pasted
- `run6/aug-samples/orig_4.jpg` / `aug_4.jpg` — 18 orig boxes, 2 pasted

Synergy with P2: copy-paste manufactures exactly the distant-scale tables
that P2 is built to detect.

## 7. Inference filter (run-6 retest)

`footage-test/run6-retest/run6_retest.py` (copy of the run-5 script; run-5
files untouched). `filter_mega_tables()` drops TABLE boxes covering >25% of
the frame, applied by wrapping `detect()` in BOTH `footage_test` and
`live_restaurant_test` (live_test bound `detect` at import, so both names
must be patched). The script also points the harness at `train6`'s
`TableDetector`/`decode_detections` and expects the checkpoint at
`run6/train-output/checkpoints-run6/best.pt` with 5,391,308 params.
Verified: imports cleanly; filter unit-tested (34% table dropped, 15%
tables kept, 34% person kept — filter is tables-only; empty input and the
exactly-25% boundary pass). Retest NOT run — no run-6 checkpoint exists yet.

**Note for the app (5 lines):** the >25%-frame rule must live in the app's
inference path too, not just the retest harness — drop any TABLE detection
whose box area exceeds 25% of the frame before occupancy counting. A real
dining table never covers a quarter of a restaurant camera frame; boxes
that big are pavement, fence, or counter false positives. The rule already
exists in the training labels; inference must match it. Apply it AFTER NMS
(so a mega-box can't suppress a real table) and BEFORE the occupied/empty
rule. Keep it tables-only — a close-up person legitimately fills the frame.

## 8. Epoch + LR recommendation

- **Epochs: 10, not 14.** Run-5 val mAP plateaued ep9→13: 0.5223 → 0.5232
  (+0.001 over 4 epochs; ep4 was 0.449). The last 4 epochs bought nothing
  on val. P2 trains jointly from step 1 (shared tower — no separate
  warm-up needed), so it needs no extra epochs beyond run 5's convergence
  point. 10 epochs also saves ~30% GPU — decisive given the 6 h budget.
  If the GPU probe shows ≤20 min/epoch, 14 epochs is affordable, but the
  marginal value is ~nil per run-5 evidence — 10 stays the recommendation.
- **LR: keep 5e-4.** Run 5 was stable at 5e-4 (loss 1.665 → 1.056, zero
  NaN). P2 adds no new instability mechanism: same shared tower, one extra
  per-level scale (init 1.0, like the others), 164k new params in the P2
  lateral/out convs with standard init. The 20-step smoke test decreased
  smoothly with no spikes. Warmup 2000 steps unchanged.

## 9. Deliverables

- `train6.py` — P2 + copy-paste, smoke-tested (this report §2)
- `footage-test/run6-retest/run6_retest.py` — with inference filter (§7)
- `run6/aug-samples/` — 8 rendered images, 4 with pastes (§6)
- `run6/smoke_test6.py`, `run6/bench6.py`, `run6/flops6.py`,
  `run6/render_aug_samples.py`, `run6/verify6.py` — all tests/benches used
- This report: `run6/p2-REPORT.md`

## 10. Open items for the parent/coordinator

1. **GPU probe first** (20 steps, ~3 min GPU): measure real s/step, then
   pick full-P2 vs P2-lite by the §4 table. Do NOT commit a 14-epoch run
   on CPU estimates alone.
2. If the probe is slow (>0.64 s/step), L2 (P2-only width-64 tower) needs
   writing — ~30 lines in `train6.py` (separate tower for level 0) + a
   re-run of the smoke tests.
3. On-device latency check for the P2 model (phone + TFLite/ONNX) before
   the app ships it — VM CPU says 3–5.5 s end-to-end, which breaks 1 fps
   if the phone behaves the same way.
4. The run-6 Kaggle notebook builder must call `train6.py` (not
   `train.py`) with `--epochs 10 --img-size 512 --batch-size 16 --lr 5e-4`
   and copy-paste left ON (default).
