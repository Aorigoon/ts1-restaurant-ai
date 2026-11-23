#!/bin/bash
# TS1 RUN 5 train-kernel push retry — Kaggle allows 2 concurrent GPU batch
# sessions; both slots are held (faceblur RUNNING + bg-removal v21 QUEUED).
# Retry the push every 20 min until it succeeds (max ~8h), then exit 0.
# Log: ~/workspace/restaurant-ai/run5/push_train_retry.log
KAGGLE="$HOME/workspace/stt-project/.venv/bin/kaggle"
DIR="$HOME/workspace/restaurant-ai/kaggle/train-run5"
LOG="$HOME/workspace/restaurant-ai/run5/push_train_retry.log"
log() { echo "[$(TZ=Asia/Karachi date '+%Y-%m-%d %H:%M:%S PKT')] $*" | tee -a "$LOG"; }
log "PUSH-RETRY START (pid $$) — every 20 min, max 24 attempts"
for i in $(seq 1 24); do
  OUT=$("$KAGGLE" kernels push -p "$DIR" 2>&1)
  RC=$?
  log "attempt #$i rc=$RC :: $OUT"
  case "$OUT" in
    *"successfully pushed"*)
      log "PUSH SUCCEEDED on attempt #$i"
      "$KAGGLE" kernels status zainislamicstudio/ts1-run5-gpu-14-epochs 2>&1 | tee -a "$LOG"
      log "PUSH-RETRY DONE"
      exit 0
      ;;
  esac
  if echo "$OUT" | grep -qi "429\|rate.limit"; then
    log "RATE LIMIT (429) — stopping all Kaggle calls, exiting for parent"
    exit 3
  fi
  if [ "$i" -lt 24 ]; then sleep 1200; fi
done
log "PUSH-RETRY TIMEOUT: no GPU slot freed in ~8h"
exit 2
