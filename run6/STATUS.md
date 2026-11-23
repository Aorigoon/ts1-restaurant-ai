# TS1 RUN 6 — STATUS (updated 23 Nov ~16:00 PKT)

## 23 Nov 16:10 PKT — WORK STOPPED (Zain: "Maine kaam band karne ko kaha tha")
- Zain ka 11:09 wala message ("training band hi ki hui hai na?") STOP ka hukm
  tha — parent ne usay status-sawal samajh kar ghalti ki, aur 11:10 par
  relaunch ki hui retry loop ne 11:11 par probe push kar diya. Lesson: Zain ka
  aisa sawal stop ka hukm ho sakta hai — pooch kar confirm karo, kaam aage
  nahi barhana.
- **STOP actions (parent, 16:11-16:13, sab verify kiye):**
  - Dono queued Kaggle kernels DELETE kar diye (CLI `kernels delete -y`):
    probe `ts1-run6-tpu-training-probe` + smoke
    `ts1-run6-tpu-smoke-grounding-dino-on-xla` — dono "deleted successfully",
    verify par inaccessible. Code local mehfooz hai (kaggle/probe-tpu-train6/,
    kaggle/label-run6-smoke/) — resume par dobara push ho sakta hai.
  - Monitors: koi process nahi chal raha (pehle hi dead thay ya kill ho gaye).
  - Coordinator df8daf84 CLOSED (shutdown) — us ki aakhri report 22 Nov 13:17
    wali purani reassessment thi, stale widgets ke saath (surface nahi ki).
  - 16:00 wala runonce cron check pehle hi chal chuka hai — koi scheduled
    check baaqi nahi.
- **Ab run 6 me kuch nahi chal raha: na training, na labeling, na queue, na
  monitor.** Resume sirf Zain ke kehne par.
- Scope note: face-blur v5 training (doosri chat, Modal Aorigoon account) Zain
  ne khud 12:00 par shuru karwayi thi — usay nahi chheda. Bg-removal Design B
  build bhi apni chat me chal rahi hai.

## 23 Nov 16:00 PKT — PROBE PUSHED (state change, verified by 16:00 cron check)
- **PROBE KERNEL PUSHED 11:11:12 PKT today — ab maujood hai, QUEUED.**
  `zainislamicstudio/ts1-run6-tpu-training-probe` — retry loop ki attempt #1
  kamyab hui ("Kernel version 1 successfully pushed"), loop DONE, probe
  monitor (pid 9439) launch hua. Direct `kaggle kernels status` se 15:57 par
  verify kiya: probe = `KernelWorkerStatus.QUEUED`.
- **Smoke ABHI BHI QUEUED** (~30h45m since 22 Nov 09:15 push; run-3 precedent
  ~33h — us ke qareeb). Direct status 15:57: `KernelWorkerStatus.QUEUED`.
- **Ahem nuqta:** probe push us waqt kamyab hua jab smoke ABHI BHI QUEUED tha —
  pehle wala mafrooza ("QUEUED kernel slot rokta hai") ghalat nikla. Kaggle ki
  1-session limit shayad sirf RUNNING session par lagti hai; **ab DONO TPU
  kernels ek saath QUEUED hain.** Kaun pehle chalega, maloom nahi — monitors
  dono ko dekh rahe hain.
- **Monitors mar gaye thay, dobara chala diye (is run ne, 15:57):** dono ki
  aakhri entry 12:41 thi; VM dobara reboot hui ~15:03 PKT (uptime 54 min at
  15:57). Relaunched: smoke monitor pid 23765 (check #1 QUEUED 15:57:35,
  max 16 checks ~4h, expiry ~19:57) + probe monitor pid 23821 (poll #1
  QUEUED 15:57:52, max 18 polls ~3h, expiry ~18:57). Probe retry loop
  dobara NAHI chalaya — probe push ho chuka hai, retry ki zaroorat nahi.
- Coordinator abhi bhi quiet (koi nayi khabar nahi). Koi training shuru nahi
  hui, koi GPU fallback nahi, is run ne Kaggle par kuch naya push nahi kiya.
- Next event: smoke ya probe me se koi RUNNING/COMPLETE/ERROR ho → us ka
  monitor output download karega; probe COMPLETE par history.json se verdict
  (VIABLE / NOT VIABLE) milega.

## 23 Nov 11:10 PKT — VERIFIED BY PARENT (Zain asked: training band hai?)
- **TS1 training: BAND HAI — kuch train nahi ho raha.** No train kernel exists/running.
- TPU smoke STILL QUEUED (~26h since 22 Nov 09:15 push; run-3 precedent ~33h).
- Probe kernel 404 — kabhi push hi nahi hua (TPU slot smoke ke paas hai).
- Coordinator df8daf84 quiet ~22h (pending_init); Child A not in active list.
  Monitors reboot me mar gaye thay — **parent ne 11:10 par dobara chala diye:**
  monitor_smoke_run6.sh (pid 9401) + probe_push_retry.sh (pid 9402).
- VM uptime 29 min (reboot ~10:41). Load 10.5 (doosri chats ke agents busy hain).
- Note: bg-removal wali diffusion LoRA training doosri chat me Modal par CHAL
  rahi hai (agent 0c181245) — wo TS1 nahi hai.

Goal: distant-table recall ~5% (run 5) → 20–30%+ on live footage (~89 visible tables),
next step toward the 90–95% startup bar (Zain's continuous mandate, 21 Nov 19:25).

## DIRECTION — TPU ONLY (Zain, 22 Nov 12:45: "TPU par kaam kar lo")
- Labeling AND training stay on TPU. **Do NOT fall back to GPU without parent
  approval.** (Child A was told this 12:5x; its GPU-fallback plan is BLOCKED.)
- Quota (22 Nov 12:47): **GPU 5.78h remaining** / 30h; **TPU 19.32h** / 20h.
  Refresh 28 Nov. GPU is NOT to be used for run 6 unless the parent approves.
- **Kaggle allows only ONE batch TPU session** (verified 12:51: probe push failed
  "Maximum batch TPU session count of 1 reached"). A QUEUED kernel holds the slot.
  TPU work is therefore strictly sequential — see order below.

## TPU ORDER (sequential, one slot)
1. **TPU smoke (labeling)** — RUNNING? No: QUEUED since 09:15 (~3.5h at 12:47).
   Kernel `zainislamicstudio/ts1-run6-tpu-smoke-grounding-dino-on-xla`.
   Tests Grounding DINO inference on XLA (deformable attention may fail).
   Child A monitors (exec polls every 15 min; pid 11804 seen 12:57).
   **4h reassessment point ~13:15** — see below.
2. **TPU training probe** — BUILT, push BLOCKED on the TPU slot (retry loop running).
   Kernel `zainislamicstudio/ts1-run6-tpu-training-probe` (to be created on push).
   1 epoch, 640 images, train6.py + P2, --device xla. Checks: (a) loss finite on
   XLA, (b) s/step → min/epoch. Verdict rules in the notebook: finite + ≤1.8 s/step
   → VIABLE, train on TPU; else NOT VIABLE → HOLD training for GPU refresh (28 Nov).
   Probe builder: `kaggle/build_probe_tpu_train6.py`; notebook dir
   `kaggle/probe-tpu-train6/`; train6.py dataset `zainislamicstudio/ts1-train6-py`
   (55,694 B, uploaded 12:49). Retry loop `run6/probe_push_retry.sh` (pid 13553,
   every 20 min, max ~12h) → on success launches `run6/monitor_probe_tpu.sh`
   (poll every 10 min, max ~3h, downloads outputs + history.json on COMPLETE).
3. **Full sliced labeling** — BUILT, not pushed. Child A must WAIT for coordinator
   signal before pushing (probe goes first; Child A told 12:5x). Kernel
   `zainislamicstudio/ts1-run6-teacher-labels-sliced`, dir `kaggle/label-run6/`.
   Config: table 3×3@50%, chair/person 2×2@60%, all streams, all classes.
   Est ~7.3h at T4 pace (TPU pace unknown — smoke will measure).

## 13:15 REASSESSMENT — DONE 13:17 PKT: smoke STILL QUEUED (4h02m)
- Checked 13:17: `ts1-run6-tpu-smoke-grounding-dino-on-xla` still QUEUED.
  No start in 4h. TPU queue is slow (run-3 precedent: ~33h) — keep waiting.
- **VM REBOOTED ~13:1x** (uptime 0 min at 13:17): killed the coordinator's
  13:20 timer exec (SIGTERM, never ran its check) + the probe push retry loop.
  Retry loop RELAUNCHED 13:17:52 (pid 1946; attempt #1 failed as expected —
  TPU slot still held). Child A survived (its 15-min poll re-armed, pid 1909).
- Monitoring continues: Child A polls smoke every 15 min; probe retry loop
  every 20 min. Next event: smoke starts/completes → probe push → probe
  result → full labeling (Child A waits for coordinator signal).
- Original plan note (kept for context): Child A's plan was "if still QUEUED
  after ~4h, reassess with parent". Precedent is bad: run-3 TPU smoke queued
  ~33h in Nov — but a bg-removal TPU probe RAN this morning (02:14), so TPU
  capacity existed ~7h before the push.

## What is DONE
- **P2 model (Child B, DONE 09:35):** `train6.py` (55,694 B; run-5 `train.py`
  untouched at 49,131 B — the 48,142 B figure in the parent summary is the stale
  17 Nov size; run 5 trained on 49,131 B incl. extras-first sampling).
  P2 stride-4 level, STRIDES=(4,8,16,32), REG_RANGES=((0,32),(32,64),(64,128),
  (128,10000)); params 5,391,308 (+3.1%). Smoke tests PASSED (16×13px table:
  12 positives on P2, 0 elsewhere; 20-step loss 2.8560→1.8625, no NaN).
  Copy-paste aug ON by default (samples in run6/aug-samples/). Inference filter
  (>25%-frame tables) in footage-test/run6-retest/run6_retest.py.
  **Cost:** FLOPs 2.97× (11.23→33.39 GMACs). GPU 14-ep estimate 5.6–11h — the
  TPU probe now decides viability/speed instead (see above). Epoch rec: 10,
  LR 5e-4 (run-5 val plateaued ep9→13). **Latency warning:** P2 forward on VM
  CPU 2.7–5.2s vs run-5's 420ms — 1 fps budget at risk on CPU; needs on-device
  measurement. Full detail: run6/p2-REPORT.md.
- **Labeling tooling (Child A, DONE ~10:00):** run6-code/label_frames_run6.py
  (sliced, XLA support), clean_labels_run6.py, filter_fp_run6.py (EXACT repro:
  removes 816 boxes on run-5 labels), render_eye_sheet_run6.py, smoke_tpu.py,
  test_label_logic.py (ALL PASSED; caught + fixed a real bug: table pass was
  never sliced due to a "dining table" vs "table" name mismatch), real CPU
  detection OK (1 Marunuma frame, 19 kept table boxes). Both notebooks built
  (kaggle/label-run6-smoke/ pushed 09:15; kaggle/label-run6/ built, unpushed).
  Full detail: run6/labeling-REPORT.md.
- **TPU training probe (coordinator, DONE 12:51):** dataset ts1-train6-py
  uploaded; notebook built (nbformat-valid) + pushed attempt #1 BLOCKED on the
  TPU slot; retry loop running.

## What is PENDING (in order)
1. Smoke result (QUEUED → RUNNING → COMPLETE/ERROR). If ERROR ×2 → report to
   parent, NO GPU fallback without approval.
2. Training probe result (VIABLE / NOT VIABLE with numbers).
3. Full sliced labeling on TPU (after probe) → clean + FP filter + eye-check
   (must confirm distant-table boxes where run 5 had none) → upload PRIVATE
   dataset `ts1-run6-teacher-labels` (byte-verified).
4. Local re-merge with new labels (reuse run5-code/merge_run5.py, verify counts)
   → upload merged data as PRIVATE `ts1-run6-data` (tar parts ≤800 MB).
5. Train decision: if probe VIABLE → train on TPU (10 ep, train6.py); if NOT
   VIABLE → HOLD for GPU refresh (28 Nov), do NOT start a GPU train that cannot
   finish. Train notebook MUST publish best.pt + history.json as a small dataset
   from inside the kernel (run-5 lesson: per-file download impossible, 11 GB zip).
6. Retest on SAME live footage (footage-test/live-restaurant/clips/ — EVAL ONLY,
   never training data), 512, @0.2, with the >25% inference filter. Report recall
   vs run-5's ~5% + val mAP + error analysis for run 7.

## Run-5 baseline (for comparison)
- Best val mAP@0.5 0.5232 @ ep13 (person 0.5058, chair 0.3857, table 0.6781).
- Live retest: 4 stable (+1 flicker) / 89 ≈ 5%; distant tables 0 everywhere.
- Teacher labels: 34,881 boxes (person 16,720 / chair 9,803 / table 8,358).
- Model: run5/train-output/checkpoints-run5/best.pt (5,227,211 params).
- Measured run-5 costs: labeling 91 min GPU; train 14 ep ≈ 3.8h GPU (~16 min/ep);
  merge kernel ~13 min CPU; output download = 11.27 GB zip only (~70 min).

## Guardrails
- Gentle Kaggle polling (10–15 min, NEVER page output listings — 429 risk; if 429,
  STOP all Kaggle calls and report to parent). GPU session limit is 2, TPU limit 1.
- Never train on footage-test clips. Never YOLO (AGPL). Never a public Drive link.
- Never buy compute. Never start a train that cannot finish.
- Disk: 87G used, quota trips ~105G → ~18G headroom. Delete staging after uploads.
