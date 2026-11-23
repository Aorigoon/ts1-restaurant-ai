#!/bin/bash
# TS1 RUN 5 train-kernel monitor — polls status, downloads outputs on COMPLETE.
# Kernel: zainislamicstudio/ts1-run5-gpu-14-epochs (pushed 01:05 PKT 22 Nov).
# Log: ~/workspace/restaurant-ai/run5/monitor_train_run5.log
# Poll every 15 min, max 40 polls (~10h: queue + ~6h train).
# NOTE: train.py has a NaN guard (aborts after 10 non-finite steps) and the
# train cell uses subprocess check=True, so a NaN abort surfaces as kernel
# ERROR — status polling catches it. No live loss visibility via CLI.
KAGGLE="$HOME/workspace/stt-project/.venv/bin/kaggle"
KERNEL="zainislamicstudio/ts1-run5-gpu-14-epochs"
LOG="$HOME/workspace/restaurant-ai/run5/monitor_train_run5.log"
OUTDIR="$HOME/workspace/restaurant-ai/run5/train-output"
START_EPOCH=$(date +%s)
log() { echo "[$(TZ=Asia/Karachi date '+%Y-%m-%d %H:%M:%S PKT')] $*" | tee -a "$LOG"; }
log "TRAIN MONITOR START (pid $$) kernel=$KERNEL max 10h, poll every 15 min"
for i in $(seq 1 40); do
  ELAPSED_MIN=$(( ($(date +%s) - START_EPOCH) / 60 ))
  STATUS_OUT=$("$KAGGLE" kernels status "$KERNEL" 2>&1)
  RC=$?
  log "poll #$i elapsed=${ELAPSED_MIN}m rc=$RC :: $STATUS_OUT"
  case "$STATUS_OUT" in
    *429*|*rate*limit*)
      log "RATE LIMIT (429) — stopping all Kaggle calls, exiting for parent"
      exit 3
      ;;
    *COMPLETE*)
      log "STATUS=COMPLETE — downloading outputs to $OUTDIR"
      mkdir -p "$OUTDIR"
      "$KAGGLE" kernels output "$KERNEL" -p "$OUTDIR" >> "$LOG" 2>&1
      log "download rc=$?"
      find "$OUTDIR" -maxdepth 2 | head -40 >> "$LOG" 2>&1
      du -sh "$OUTDIR" >> "$LOG" 2>&1
      for f in "$OUTDIR/checkpoints-run5/history.json"; do
        if [ -f "$f" ]; then log "--- history.json ---"; cat "$f" >> "$LOG" 2>&1; fi
      done
      log "MONITOR DONE: COMPLETE, outputs downloaded"
      exit 0
      ;;
    *FAILED*|*ERROR*|*CANCELLED*)
      log "STATUS=FAILED/ERROR/CANCELLED — fetching partial outputs/log"
      mkdir -p "$OUTDIR"
      "$KAGGLE" kernels output "$KERNEL" -p "$OUTDIR" >> "$LOG" 2>&1
      find "$OUTDIR" -maxdepth 3 | head -60 >> "$LOG" 2>&1
      log "MONITOR DONE: kernel failed — see log above"
      exit 1
      ;;
  esac
  if [ "$i" -lt 40 ]; then sleep 900; fi
done
log "MONITOR TIMEOUT: still not complete after ~10h (40 polls)"
exit 2
