#!/bin/bash
# TS1 RUN 6 — TPU training probe push retry loop.
# Kaggle allows ONE batch TPU session; the labeling smoke kernel holds it
# while QUEUED, so this push fails until the smoke completes. Retry every
# 20 min, max ~12h. On success, launches the probe monitor and exits.
# Log: ~/workspace/restaurant-ai/run6/probe_push_retry.log
KAGGLE="$HOME/workspace/stt-project/.venv/bin/kaggle"
DIR="$HOME/workspace/restaurant-ai/kaggle/probe-tpu-train6"
LOG="$HOME/workspace/restaurant-ai/run6/probe_push_retry.log"
MONITOR="$HOME/workspace/restaurant-ai/run6/monitor_probe_tpu.sh"
log() { echo "[$(TZ=Asia/Karachi date '+%Y-%m-%d %H:%M:%S PKT')] $*" | tee -a "$LOG"; }
log "PROBE PUSH RETRY START (pid $$) attempt every 20 min, max ~12h"
for i in $(seq 1 36); do
  OUT=$("$KAGGLE" kernels push -p "$DIR" 2>&1)
  RC=$?
  log "attempt #$i rc=$RC :: $(echo "$OUT" | tail -1)"
  if echo "$OUT" | grep -qi "successfully pushed"; then
    log "PROBE PUSHED — launching monitor"
    nohup "$MONITOR" >> "$HOME/workspace/restaurant-ai/run6/monitor_probe_tpu.log" 2>&1 &
    log "monitor pid $! — retry loop DONE"
    exit 0
  fi
  if echo "$OUT" | grep -qi "429\|rate limit"; then
    log "RATE LIMIT (429) — stopping all Kaggle calls, exiting for parent"
    exit 3
  fi
  if [ "$i" -lt 36 ]; then sleep 1200; fi
done
log "RETRY TIMEOUT: probe still not pushed after ~12h"
exit 2
