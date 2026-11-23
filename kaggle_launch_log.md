# TS1 run 2 — Kaggle launch log

Owner: Kaggle launch subagent (session d53900dc-bd80-46e0-af34-0248293cc705).
Zain decided 2026-11-15 17:25 PKT: "Kaggle par kar lo" — Colab free GPU
quota exhausted, 18:00 Colab retry removed. Parent agent talks to Zain;
this log is the handoff record — if this agent is interrupted, the next
agent continues from here.

## Key facts
- Project: `~/workspace/restaurant-ai/` · Model: from-scratch 5.23M-param
  table detector (person / chair / dining table), COCO 2017 subset
  (32k train / 500 val), 25 epochs, batch 32, 320x320.
- Run 1 (Colab, 15 Nov 07:20–10:50): 25 epochs done but DIVERGED —
  loss NaN from epoch 3, val mAP@0.5 = 0.000. Cause: fp16 IoU loss
  overflow + BatchNorm poison.
- Fixed script: `train.py` (46,347 bytes) — fp32 loss, clamped reg,
  LR 1e-3, warmup 1000, grad clip 1.0, NaN guard (aborts after 10
  non-finite steps). Run 2 is FRESH: --no-resume, checkpoints-v2 /
  demo-v2. Colab path untouched (no train.py change needed for Kaggle).
- Kaggle auth: `~/.kaggle/kaggle.json` (600, zainislamicstudio).
  NEVER print/log the credential. CLI: `~/workspace/stt-project/.venv/bin/kaggle`.
- Kernel: `zainislamicstudio/ts1-run2-table-detect` (T4 GPU, internet on)
  from `kaggle/run2/` (builder: `kaggle/build_run2_notebook.py`).
  https://www.kaggle.com/code/zainislamicstudio/ts1-run2-table-detect
- COCO data: public dataset `awsaf49/coco-2017-dataset` (26.9 GB,
  102,883 downloads) attached as dataset_source — mounted input, no
  download into the ~20 GB working disk. Layout inside mount:
  `coco2017/{train2017, val2017, annotations}`. Notebook discovers the
  root (flat `/kaggle/input/<slug>/` vs `/kaggle/input/datasets/<owner>/<slug>/`)
  and symlinks the three dirs into writable `/kaggle/working/coco`
  (build_index writes index_*.json into data_dir; /kaggle/input is
  read-only).
- train.py is fetched in-kernel from Muse storage
  (https://muse.ai/files/1313848025150940/28840431935599129/qe9ux0rvqztpriptmydkadd0/train.py,
  expires 2026-11-17 05:53 UTC) and size-verified (46347 bytes) before
  training. NOTE: the link could NOT be verified from this VM
  (egress proxy 403 + browser fetch blocked) — it was created by
  remote-storage upload and is within its expiry; the in-kernel size
  assert is the fail-fast guard. If wget fails, fallback = upload
  train.py as a small Kaggle dataset.
- QUOTA — VERY TIGHT: 27h reset Sat 09:06 PKT; STT used ~22.3h;
  ~4.7h left. Run 2 needs ~3.5h training (Colab run 1: ~8.5 min/epoch
  on T4) + ~5 min setup/index — NO download this time. No wasted runs.
  Queue wait burns no quota. If quota kills the run mid-way,
  checkpoints every 5 epochs (in /kaggle/working) keep resume possible
  — download outputs + report, do NOT start a resume session (no quota
  left for it).
- MONITORING LIMIT (proven on STT): live logs are NOT available via
  CLI while a kernel runs (`kernels output` serves the last COMPLETED
  version only). Monitoring = status polls; loss visible only after
  the run ends/fails. Fast-fail detection: any kernel dying in the
  first ~15 min gets its log pulled immediately. RUNNING past ~40 min
  means setup + epoch 0–3 passed (epoch 3 is where run 1 broke);
  the NaN guard aborts loudly if loss goes non-finite. Full loss curve
  (steps 100/200, epochs 0–4) comes from the final log + history.json.
- HARD RULES: no purchase, no payment, only account zainislamicstudio,
  do not touch Colab, do not break train.py's Colab path. If loss goes
  NaN or the run fails: report to parent immediately, do NOT re-push.

## Timeline (PKT, Asia/Karachi)
- 17:27 Sun — Launch agent started. Verified: no kernel RUNNING
  (s4 COMPLETE, s3/s2/s1 CANCEL_ACKNOWLEDGED, benchmark COMPLETE).
  STT launch log + s4 notebook pattern read. train.py read:
  --skip-download + --data-dir layout confirmed; index JSONs are
  written into data_dir (hence the symlink trick, no code change).
- 17:30 Sun — COCO dataset found: awsaf49/coco-2017-dataset, 26.9 GB.
  File listing confirms coco2017/annotations/instances_train2017.json
  (470 MB) + instances_val2017.json (20 MB). train2017/val2017
  presence inferred from total size (26.9 GB ≈ train 18 + val 1 +
  test 6 + annotations 0.8) — kernel setup cell verifies counts
  (>=100k train, >=4k val) and fails fast if missing.
- 17:35 Sun — Kernel dir built (kaggle/run2/): train.ipynb (5 cells)
  + kernel-metadata.json (dataset_sources awsaf49/coco-2017-dataset,
  enable_gpu + enable_internet, title "TS1 run2 table detect").
  Setup cell compile-checked. One bug caught pre-push: malformed
  assert line in the setup cell (fixed in build_run2_notebook.py).
- 17:36 Sun — Kernel v1 PUSHED (no dataset-source warning — source
  accepted): https://www.kaggle.com/code/zainislamicstudio/ts1-run2-table-detect
  Status RUNNING immediately — no queue wait (like s4; s3 waited 4h).
  Monitor chunk 1 launched (60 min, 5-min polls; log
  kaggle-run2/monitor.log). Expected: setup ~3-5 min, epoch 0 ~9 min,
  epoch 3 passed ~40 min in, 25 epochs done ~21:10-21:20 PKT if the
  T4 pace matches Colab run 1 (~8.5 min/epoch).
- 18:23 Sun — Chunk 1 SIGTERM'd after ~53 min (runtime restart, same
  pattern as STT). Log: RUNNING at every 5-min check 17:30–18:20.
  Kernel verified RUNNING again via CLI at 18:23 (~54 min in).
  Milestone: setup (~4 min) + ~50 min training ≈ epoch 5–6 — PAST
  epoch 3, where run 1 broke. The NaN guard would have aborted the
  run loudly within the first epochs if loss went non-finite, so
  still-RUNNING here strongly suggests the fp32 fix is holding.
  (Loss numbers themselves are only visible after the run ends —
  no live logs via CLI.) Monitor chunk 2 launched (110 min, 10-min
  polls). Expected completion ~21:10–21:20 PKT.
- 20:13 Sun — Kernel COMPLETE (chunk 2 caught it; RUNNING at every
  10-min check 18:23–20:04). Total wall time ~2h44m (pushed 17:29);
  kernel log time 9,362s (~2.6h GPU). Faster than the Colab estimate:
  epoch 0 took 9.6 min, epochs 1–24 steady 6.0–6.1 min.
  SETUP VERIFIED: T4 15,360 MiB, torch 2.11.0+cu130, train.py 46,347
  bytes (Muse link worked on Kaggle), COCO root
  /kaggle/input/datasets/awsaf49/coco-2017-dataset/coco2017
  (datasets/ layout — flat path did not exist; discovery worked),
  train2017 118,287 files, val2017 5,000 files, 32,000 train /
  500 val images, 1,000 steps/epoch, resume=false.
  LOSS — FINITE AND DECREASING ALL 25 EPOCHS (the fix worked):
  ep0 1.658 (step 100: 2.048, step 200: 1.943) → ep1 1.391 →
  ep2 1.302 → ep3 1.249 (PAST epoch 3, where run 1 went NaN) →
  ep4 1.213 → ep9 1.105 → ep14 1.024 → ep19 0.953 → ep24 0.926.
  Zero non-finite-loss warnings in the log.
  VAL mAP@0.5: ep4 0.233 → ep9 0.275 → ep14 0.282 (BEST) → ep19
  0.275 → ep24 0.267. Best (ep14) per-class: person 0.4957, chair
  0.0657, dining table 0.2847. Final eval (final.pt): 0.267
  (person 0.4922, chair 0.0525, dining table 0.2551).
  Honest read: a working from-scratch detector, but modest — person
  decent (0.50), dining table 0.28, chair weak (0.07). mAP
  plateaued after ep14 while loss kept falling (mild overfitting);
  best.pt (ep14) is the model to use. Full log:
  kaggle-run2/ts1-run2-table-detect.log (678 lines).
  QUOTA: run used ~2.6–2.7h of the ~4.7h remaining → ~2.0h left.
  Full outputs download started (background) to kaggle-run2/.
- 20:17 Sun — Outputs DOWNLOADED + VERIFIED (431 MB total) in
  kaggle-run2/: checkpoints-v2/ (best.pt + checkpoint_ep4/9/14/19/24.pt
  + final.pt, 60.1 MB each, all 7 sha256-distinct; best.pt sha256
  02d2c18c…, final.pt a9198dbe…), history.json (25 records, matches
  the log exactly, best mAP 0.2820333 @ ep14), demo-v2/demo_1–6.jpg
  (all valid JPEGs; detections 43/9/9/3/28/52 with the final model at
  score_thresh 0.05), coco/index_train.json (8.72 MB) +
  index_val.json, train.py (byte-identical to the local fixed script),
  full kernel log (678 lines), monitor.log. TASK COMPLETE.
  Remaining Kaggle quota ≈ 2.0h (of the 27h reset). Next steps (parent):
  real-footage test on test_footage/, speed check vs 70–80 ms target,
  ONNX export, TS1 Phase 1 demo delivery to Zain.
