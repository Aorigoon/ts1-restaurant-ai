#!/bin/bash
# TS1 RUN 6 — TPU training probe monitor. Polls status, downloads outputs
# on COMPLETE, prints the probe verdict from history.json.
# Kernel: zainislamicstudio/ts1-run6-tpu-training-probe
# Log: ~/workspace/restaurant-ai/run6/monitor_probe_tpu.log
# Poll every 10 min, max 18 polls (~3h: queue + setup + 40 steps + val).
KAGGLE="$HOME/workspace/stt-project/.venv/bin/kaggle"
KERNEL="zainislamicstudio/ts1-run6-tpu-training-probe"
LOG="$HOME/workspace/restaurant-ai/run6/monitor_probe_tpu.log"
OUTDIR="$HOME/workspace/restaurant-ai/run6/probe-output"
log() { echo "[$(TZ=Asia/Karachi date '+%Y-%m-%d %H:%M:%S PKT')] $*" | tee -a "$LOG"; }
log "PROBE MONITOR START (pid $$) kernel=$KERNEL max ~3h, poll every 10 min"
for i in $(seq 1 18); do
  STATUS_OUT=$("$KAGGLE" kernels status "$KERNEL" 2>&1)
  RC=$?
  log "poll #$i rc=$RC :: $STATUS_OUT"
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
      find "$OUTDIR" -maxdepth 3 | head -30 >> "$LOG" 2>&1
      for f in "$OUTDIR/checkpoints-probe/history.json"; do
        if [ -f "$f" ]; then log "--- history.json ---"; cat "$f" >> "$LOG" 2>&1; fi
      done
      log "MONITOR DONE: COMPLETE, outputs downloaded — read verdict above"
      exit 0
      ;;
    *FAILED*|*ERROR*|*CANCELLED*)
      log "STATUS=FAILED/ERROR/CANCELLED — fetching partial outputs/log"
      mkdir -p "$OUTDIR"
      "$KAGGLE" kernels output "$KERNEL" -p "$OUTDIR" >> "$LOG" 2>&1
      find "$OUTDIR" -maxdepth 3 | head -40 >> "$LOG" 2>&1
      log "MONITOR DONE: probe kernel failed — see log above"
      exit 1
      ;;
  esac
  if [ "$i" -lt 18 ]; then sleep 600; fi
done
log "MONITOR TIMEOUT: still not complete after ~3h (18 polls)"
exit 2
