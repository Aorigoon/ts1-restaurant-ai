#!/bin/bash
# TS1 RUN 6 TPU smoke monitor — polls kernel status every 15 min (gentle;
# NEVER page output listings — 429 risk). Exits when the kernel reaches a
# terminal state (downloads output on COMPLETE) or after ~4h still queued.
# Log: ~/workspace/restaurant-ai/run6-code/smoke_monitor.log
KAGGLE="$HOME/workspace/stt-project/.venv/bin/kaggle"
KERNEL="zainislamicstudio/ts1-run6-tpu-smoke-grounding-dino-on-xla"
LOG="$HOME/workspace/restaurant-ai/run6-code/smoke_monitor.log"
OUT="$HOME/workspace/restaurant-ai/run6/smoke-output"
log() { echo "[$(TZ=Asia/Karachi date '+%Y-%m-%d %H:%M:%S PKT')] $*" | tee -a "$LOG"; }
log "SMOKE-MONITOR START (pid $$) — every 15 min, max 16 checks (~4h)"
for i in $(seq 1 16); do
  OUT_TXT=$("$KAGGLE" kernels status "$KERNEL" 2>&1)
  RC=$?
  log "check #$i rc=$RC :: $OUT_TXT"
  if echo "$OUT_TXT" | grep -qi "429\|rate.limit"; then
    log "RATE LIMIT (429) — stopping all Kaggle calls, exiting for parent"
    exit 3
  fi
  case "$OUT_TXT" in
    *"COMPLETE"*)
      log "SMOKE COMPLETE — downloading output to $OUT"
      mkdir -p "$OUT"
      "$KAGGLE" kernels output "$KERNEL" -p "$OUT" 2>&1 | tee -a "$LOG"
      log "SMOKE-MONITOR DONE: COMPLETE"
      exit 0
      ;;
    *"FAILED"*|*"CANCELLED"*|*"ERROR"*)
      log "SMOKE-MONITOR DONE: terminal state (see above)"
      exit 1
      ;;
  esac
  if [ "$i" -lt 16 ]; then sleep 900; fi
done
log "SMOKE-MONITOR TIMEOUT: still not terminal after ~4h"
exit 2
