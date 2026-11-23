# TS1 run-3 — Kaggle TPU fallback status

Colab session 1 FAILED 00:47 PKT 17 Nov (Drive mount needed a phone
verification, Zain was asleep, prompt expired; 0 epochs). TPU is now the
training route. Deadline: training done by ~08:30 PKT 17 Nov.

## 1. XLA port of train.py — DONE + CPU-verified

`~/workspace/restaurant-ai/train.py` (46,347 -> 47,906 bytes; original
backed up at `train.py.pre-xla`). Minimal diff, all new code XLA-gated:

- `--device cuda|xla|cpu` flag (default `cuda`); `CFG["device"]`.
- `get_device()`: `--device xla` -> `xm.xla_device()`; `--device cpu` ->
  CPU directly. The CUDA branch is untouched.
- `GradScaler` was already CUDA-only; `autocast` already CUDA-gated.
  No change needed there.
- Optimizer step: `xm.optimizer_step(optimizer)` on XLA (flushes the
  graph), plain `optimizer.step()` otherwise.
- `decode_detections()`: on XLA, outputs move to CPU first —
  `batched_nms` has no XLA kernel. (Eval/demo only.)
- `save_checkpoint()`: on XLA uses `xm.save` (moves tensors to CPU,
  master ordinal only); otherwise `torch.save` with identical state.
- Checkpoint load: XLA loads with `map_location="cpu"`
  (`load_state_dict` moves params to the model device afterwards);
  CUDA keeps `map_location=device` via the `_load_map_location` helper.
- `torch_xla` is imported lazily (`_xm()`); CUDA/CPU runs never need it.

CPU verification (local venv, torch 2.15 CPU, 16 Nov ~22:40 PKT):
- import + forward: 5,227,211 params, correct output shapes.
- `get_device` fail-fast preserved (default cfg raises without GPU);
  `--device` parsing OK (default cuda).
- Tiny 1-epoch run (64 train / 16 val mini set from merged extras):
  exit 0, loss 2.190 finite, eval + checkpoint + 6 demo frames all ran.
- Resume test: resumed from final.pt at epoch 1, loss 2.190 -> 2.084
  (decreasing). The resume path Colab session 2 needs is intact.
- CUDA path verified by diff inspection only (no GPU on this VM):
  every new branch evaluates false on CUDA.

Known XLA perf note (not a blocker): FCOS target shapes vary with the
number of GT boxes per image, so XLA recompiles when that count changes;
`int(pos.sum())` / `float(loss)` sync per step. The full run may be
slower per step than the T4 run-2 pace (~6.2 min/epoch). No fix attempted
(bucketing/padding is out of scope for the fallback).

## 2. Kaggle assets (ALL PRIVATE)

| Asset | Slug | Status |
|---|---|---|
| train.py (XLA port) dataset | `zainislamicstudio/ts1-train-py-xla` | ready (47,906 B) |
| Merged run-3 data | `zainislamicstudio/ts1-run3-data` | ready (629 MB) |
| Smoke kernel | `zainislamicstudio/ts1-run3-tpu-smoke-test` | QUEUED since 22:42 PKT 16 Nov |
| Full-run kernel | `zainislamicstudio/ts1-run3-tpu-full-run` | BUILT, push BLOCKED (see §4) |

Builder: `~/workspace/restaurant-ai/kaggle/build_tpu_notebook.py`
`[smoke|full]` — one builder, two modes. Kernel dirs:
`kaggle/tpu/` (smoke) and `kaggle/tpu-full/` (full run).
If train.py changes again, re-upload it to `ts1-train-py-xla` as a new
dataset version (the kernel asserts the exact byte size, 47,906).

## 3. Smoke test — NO RESULT YET (still queued, ~12h50m at 11:32 PKT)

Kernel `ts1-run3-tpu-smoke-test`: 1 epoch, 3,200 train / 128 val images,
`--device xla`. Pushed 22:42 PKT 16 Nov. Still `QUEUED` at 10:17 PKT
17 Nov (~11h35m in queue). Queue burns no quota. Poll loop running;
result will be checked the moment it reaches a terminal state.
11.5h is far beyond a normal demand queue. Quota is RULED OUT:
`kaggle quota` (verified 11:32 PKT 17 Nov) shows TPU used 0.00h,
remaining 20.00h of 20.00h total — the quota is full. Remaining
suspects: identity verification (TPU kernels reportedly need it
beyond phone verification; no CLI way to check it) or genuine
hardware demand. Browser check of kaggle.com was cancelled (Zain
gave the CLI route instead; no sign-in).
`kaggle kernels list` shows no other kernel running or holding the
slot; the smoke kernel is the only TPU kernel on the account.
No Kaggle TPU outage found in public sources (checked 04:08 PKT) —
this is a demand queue ("free TPU availability is limited, you may
wait in a queue at busy times"). Session max 9h.

## 4. Full run — BUILT, blocked by Kaggle's 1-TPU-session limit

Pushing the full-run kernel returns:
`Kernel push error: Maximum batch TPU session count of 1 reached.`
The queued smoke kernel holds the single session slot. Pushing the
full-run content as v2 of the smoke kernel was also rejected with the
same error. The full run can only be pushed once the smoke kernel
reaches COMPLETE/FAILED.

Do NOT delete the queued smoke kernel to free the slot: it has ~3h44m
of queue seniority, and a fresh push would join the back of the
hardware queue. The session-slot block only matters after hardware
frees up — at that point the smoke kernel runs first (~20 min),
validates the port, and frees the slot for the full run.

Launch (the moment the smoke kernel terminates):
```
cd ~/workspace/restaurant-ai/kaggle/tpu-full
~/workspace/stt-project/.venv/bin/kaggle kernels push -p .
~/workspace/stt-project/.venv/bin/kaggle kernels status zainislamicstudio/ts1-run3-tpu-full-run
```
Full run: 25 epochs, defaults (32,000 train / 500 val subset, batch 32),
checkpoints every 5 epochs + best + final in `checkpoints-tpu-full/`,
loss guard in train.py (aborts after 10 non-finite steps).

## 5. Quota — VERIFIED via `kaggle quota` (11:32 PKT 17 Nov)

| resource | used | remaining | total | refresh |
|----------|------|-----------|-------|---------|
| GPU      | 28.17h | 1.83h | 30.00h | 21 Nov 05:00 PKT |
| TPU      | 0.00h | 20.00h | 20.00h | 21 Nov 05:00 PKT |

Earlier estimates (27h cycle, reset 09:06 PKT, GPU ~2.0h left) were
wrong — the cycle is 30h GPU / 20h TPU, refresh 21 Nov 05:00 PKT.
TPU: 0h used so far (queue burns no quota). Smoke ~0.3h, full run
est. ~3-4h (run 2 on T4 took ~2.6h; XLA recompile may add time).
GPU: 1.83h remaining — the 14-epoch run (~1.6h) fits with ~14 min
margin.

## 6. Timeline vs deadline (08:30 PKT 17 Nov)

- 04:08 PKT: smoke still queued (5h26m). ~4h22m left.
- 05:51 PKT: smoke still queued (7h09m). ~2h39m left.
- 07:33 PKT: smoke still queued (8h51m). ~57 min left.
- 08:36 PKT: smoke still queued (9h54m). **Deadline 08:30 PASSED —
  no training ran.** The full run will still be launched the moment
  the slot frees — the training is needed, just late. Best case now:
  smoke starts soon (~20 min run), full run pushed ~09:00, hardware
  queue unknown, 25 epochs ~3-4h -> done ~12:30-13:30 at best.
- 10:17 PKT: smoke still queued (11h35m). At this duration the queue
  looks less like demand and more like an account-side hold
  (identity verification / floating quota). Recommend the parent
  verify TPU eligibility + remaining quota on kaggle.com, and weigh
  the Colab retry now that Zain is awake (he can complete the phone
  verification that failed session 1).
- The bottleneck is Kaggle TPU hardware availability, outside our
  control. Nothing on the CLI side can accelerate the queue.
- 11:20 PKT: Colab free T4 quota EXHAUSTED (browser tried 3 times;
  2h idle wait overnight ate it). Kaggle GPU is now the PRIMARY
  route (see section 7). TPU polling continues in parallel.
- 11:32 PKT: quota VERIFIED via `kaggle quota` (Zain's tip):
  GPU 1.83h left (30h total), TPU 20.00h left (0 used), refresh
  21 Nov 05:00 PKT. TPU queue is NOT a quota problem. Browser
  check of kaggle.com cancelled (CLI route instead).
- 13:09 PKT: GPU run-3 COMPLETE (best mAP@0.5 0.412 @ ep9; see
  section 7). TPU full run now optional — parent's call.
- 14:29 PKT: smoke still queued (15h47m). Polling continues.
- 15:00 PKT: Zain ordered RUN 4 (512 input, distant tables). See
  section 8.

## 8. RUN 4 prep (COMPLETE 16:36 PKT 17 Nov — verified by parent)

Run 4 = 512 input (320 -> 512) + same merged data (ts1-run3-data),
14 epochs, TPU (GPU quota only 0.32h left — GPU training off until
21 Nov refresh; TPU 20h untouched).
- train.py: `--img-size` flag added (default 320 — old kernels
  unaffected; all code already used cfg["img_size"]). New size
  48,013 B (was 47,906). CUDA/XLA paths untouched.
- CPU verify at 512 — DONE: forward shapes OK (64/32/16 grids,
  params 5,227,211 unchanged); dataset resize verified (sample
  tensor (3, 512, 512), boxes in 512 coords — training is truly
  512-native); 1-epoch mini run (batch 2, num_workers 0 — first
  attempt OOM-killed on this 6 GB VM at batch 8 + 4 workers)
  exit 0, loss 2.190 finite, eval + checkpoint + 6 demo frames
  all ran. REG_RANGES ((0,64),(64,128),(128,10000)) are
  input-pixel bands — scale-adaptive, no change needed for 512.
- train.py on Muse storage (for Colab):
  https://muse.ai/files/1313848025150940/1159719829836373/cwh7mpsb9ve8kosu79immdxk/train.py
  (48,013 B, expires 19 Nov 15:29 PKT).
- ts1-train-py-xla dataset NEW VERSION pushed + verified
  (downloaded back: 48,013 B, --img-size present). Kernel asserts
  48,013 B.
- TPU kernel BUILT (not pushed — smoke kernel still holds the slot):
  `zainislamicstudio/ts1-run4-tpu-512` (`kaggle/tpu-run4/`),
  `--device xla --img-size 512 --epochs 14 --batch-size 32`.
  Batch 32: TPU v2-8 has 8 GB/core; 4 imgs/core at 512 with a tiny
  5.2M-param model fits comfortably.
  Push the moment the smoke kernel terminates:
  `cd kaggle/tpu-run4 && kaggle kernels push -p .`
- Polling: the TPU subagent ended 16:36 without a final report
  (all prep files verified complete by parent). Smoke-kernel
  polling now via hourly cron `ts1-tpu-smoke-watch` (pushes the
  run-4 kernel the moment the slot frees + reports to the TS1
  chat, then removes itself).
- **Colab run-4 RUNNING (20:08 PKT 17 Nov, webmasensei free T4):**
  feedscales dropped (passkey), webmafeed no GPU backend;
  webmasensei T4 connected first try. Notebook Untitled1
  (1MEK6q8HY0rvHRP1gv35GnupMBU0n6ryO). Counts verified exact
  (train 121,877/890,524; val 5,542/40,971). Training:
  `--epochs 14 --img-size 512 --batch-size 16`, ckpt dir
  `/content/drive/MyDrive/restaurant-ai/checkpoints-run4-512`
  (webmasensei Drive). Epoch 0 loss 2.075 -> 1.764 (step 700),
  no NaN. Pace ~15 min/epoch -> ~3.5h total, ETA ~23:30-23:45
  PKT. **TPU kernel is now BACKUP ONLY — do not push while
  Colab run-4 is running/completed** (cron `ts1-tpu-smoke-watch`
  updated 20:14 to enforce this). Evening-check cron
  `ts1-run4-colab-evening-check` REMOVED 20:14 (never fired,
  was disabled).
- **Colab run-4 FAILED 20:28 PKT 17 Nov — NaN abort, epoch 1
  step 809.** Epoch 0 clean (loss 2.075 -> 1.550); epoch 1
  non-finite from step 608, guard aborted at count 10; runtime
  disconnected afterwards. NOTHING saved (save_every was 5).
  Cause: LR 1e-3 too high for 512 + batch 16 (run 3 was fine
  at batch 32 + 320 + 1e-3). Loss code itself is protected
  (degenerate boxes filtered, IoU eps 1e-6, fp32 loss, GradScaler
  on CUDA) — this was recipe divergence, not a data bug.
- **RECIPE FIXED 21:0x PKT 17 Nov — train.py now 48,142 B:**
  warmup_steps 1000 -> 2000 (1 epoch of images at batch 16,
  same as run 3's 1000x32); save_every 5 -> 2; relaunch passes
  `--lr 5e-4` (linear scaling for batch 16). CPU verify OK
  (512 forward, 5,227,211 params). Dataset `ts1-train-py-xla`
  NEW VERSION pushed + verified by download-back (48,142 B,
  warmup 2000 present). TPU kernel `kaggle/tpu-run4/train.ipynb`
  assert updated to 48142 (TPU uses batch 32 + default LR 1e-3,
  same ratio as run 3). **Muse storage re-upload DECLINED by
  Zain (approval prompt 21:0x) — no new link; relaunch must
  fetch train.py from the Kaggle dataset (kaggle CLI) unless he
  approves the upload later.** Relaunch needs: fresh runtime +
  Drive re-mount (user grants) + data setup redo + Zain's
  go-ahead.
- **RELAUNCH 21:03 PKT 17 Nov (user reconnected the runtime):**
  check showed T4 still connected, Drive mount ALIVE (no
  re-mount/permission needed), /content/coco fully intact
  (121,877/5,542), train.py + kaggle.json still in /content —
  same runtime, not a fresh VM. Checkpoints dir has only
  history.json, no .pt. Relaunch: fixed train.py from Kaggle
  dataset (48,142 B, verify warmup 2000) + train with
  `--lr 5e-4 --no-resume`, same ckpt dir. No data setup redo.
  **21:11: RELAUNCH RUNNING** — fixed train.py verified in
  Colab (48,142 B, warmup 2000, save_every 2); cell [26];
  epoch 0 loss 2.158 -> 1.930 (step 500), no NaN; ETA
  ~00:35-00:45 PKT; checkpoints every 2 epochs.
  **08:37 18 Nov: RELAUNCH STOPPED at epoch 9/14** (runtime
  disconnected ~23:41 PKT during epoch 10, no error). Fix
  worked — NO NaN; loss ep0 1.662 -> ep9 1.0296. **Epoch 9
  val mAP@0.5 = 0.4409** (person 0.5303, chair 0.0731, table
  0.7193) — beats run 3 best (0.412 / 0.701). Checkpoints in
  webmasensei Drive checkpoints-run4-512: best.pt +
  checkpoint_ep1/3/5/7/9.pt + history.json (best.pt = ep9
  model). TPU slot FREE (smoke kernel status COMPLETE 07:34
  after ~33h queue; TPU quota 19.79h left); smoke-watch cron
  removed itself. BUT the smoke TEST failed (verified from
  ~/workspace/smoke-out/ts1-run3-tpu-smoke-test.log): loss
  non-finite from epoch 0 step 1, guard aborted at step 10 —
  the XLA loss path is broken (not an LR issue: step 1, LR
  ~1e-6, random init). Also ~34s/step (XLA recompiles) —
  far too slow even if the loss worked. TPU route NOT
  viable until the XLA port is fixed. Next: test ep9 model
  on live footage, or resume last 4 epochs (10-13, ~61 min)
  on Colab (data setup redo). Colab is the only working
  route. (Relaunch cell is Cell 11, not 26.)

## 7. GPU run (Kaggle, PRIMARY since 11:20 PKT 17 Nov)

Kernel `zainislamicstudio/ts1-run3-gpu-run-14-epochs` (PRIVATE).
Built by `kaggle/build_tpu_notebook.py gpu` (same setup as the TPU
full run: ts1-run3-data + COCO input + merged copy + count verify;
accelerator GPU, `--device cuda`). Pushed 11:22 PKT, status
**RUNNING immediately** — no GPU queue wait.
- 14 epochs (NOT 25): GPU quota 1.83h remaining (verified via
  `kaggle quota`, 30h total / 28.17h used); setup ~10 min +
  ~6.2 min/epoch -> ~1.6h, ~14 min margin. Run 2's best was also at
  epoch 14. Checkpoints every 5 epochs + best + final in
  `checkpoints-gpu/`; loss guard in train.py.
- **COMPLETE 13:09 PKT 17 Nov** (1h47m wall, 1.51h GPU). **Best val
  mAP@0.5 = 0.412 @ epoch 9** (run 2: 0.282 @ ep14). Per-class @ ep9:
  person 0.471, chair 0.064, dining table **0.701** (run 2: 0.496 /
  0.066 / 0.285) — table +0.42, the TableMate + teacher data worked.
  Loss 1.664 -> 1.010, finite throughout, no NaN. Caveat: val mix
  changed (merged val = 5,000 COCO + 542 extras vs run 2's COCO-only
  500), so the numbers are not perfectly comparable; the real test
  is the live-footage test. Chair still weak (0.064) — Phase 2.
- Checkpoints: `kaggle/gpu/output/extracted/checkpoints-gpu/`
  (best.pt = ep9, final.pt = ep13, checkpoint_ep4/ep9.pt,
  history.json) + `demo-gpu/` (6 frames) + kernel log. The 990 MB
  extracted COCO copies were deleted (redundant); the 821 MB
  `_output_.zip` is kept.
- GPU quota after the run: 0.32h remaining (used 29.68h/30h) —
  no more GPU runs this week. Refresh 21 Nov 05:00 PKT. TPU still
  20.00h untouched.
- Poll: `kaggle/poll_gpu.sh` (status every 5 min; outputs downloaded
  on COMPLETE to `kaggle/gpu/output/`). Mid-run loss is NOT
  available via CLI — `kaggle kernels pull` on a RUNNING kernel
  returns the source-only notebook (0 outputs) and `kernels output`
  returns nothing until completion (verified 12:13 PKT). Loss/mAP
  come at completion via history.json + run.log; the live log is
  visible only on the kernel page in a browser.
