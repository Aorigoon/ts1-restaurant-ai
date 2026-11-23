#!/bin/bash
# TS1 run 2 Kaggle monitor — one chunk.
# Usage: monitor_run2.sh <duration_minutes> <interval_seconds> <chunk_label>
# Polls kernel status; logs to kaggle-run2/monitor.log.
# Exits 0 on a TERMINAL state (COMPLETE / ERROR / CANCELLED / ...).
# Exits 2 when the time cap is reached (relaunch the next chunk).
# Transient errors (no status returned) are logged and retried, never fatal.
set -u
KAGGLE=~/workspace/stt-project/.venv/bin/kaggle
SLUG="zainislamicstudio/ts1-run2-table-detect"
LOG=~/workspace/restaurant-ai/kaggle-run2/monitor.log
mkdir -p "$(dirname "$LOG")"
DUR_MIN="${1:-60}"
INTERVAL="${2:-300}"
LABEL="${3:-chunk}"
END=$(( $(date +%s) + DUR_MIN * 60 ))

log() { echo "[$(TZ=Asia/Karachi date '+%H:%M %d %b')] $LABEL $*" | tee -a "$LOG"; }

log "START monitor (cap ${DUR_MIN} min, poll every ${INTERVAL}s)"
while true; do
  OUT=$("$KAGGLE" kernels status "$SLUG" 2>&1) || true
  STATUS=$(echo "$OUT" | grep -o 'KernelWorkerStatus\.[A-Z_]*' | head -1 || true)
  if [ -z "$STATUS" ]; then
    log "TRANSIENT-ERROR (no status; will retry): $(echo "$OUT" | head -c 200 | tr '\n' ' ')"
  else
    log "$STATUS"
    case "$STATUS" in
      *RUNNING*|*QUEUED*|*INITIALIZING*|*PENDING*) ;;
      *) log "TERMINAL STATE: $STATUS — monitor exiting"; exit 0 ;;
    esac
  fi
  NOW=$(date +%s)
  [ "$NOW" -ge "$END" ] && { log "TIME CAP reached (${DUR_MIN} min) — relaunch next chunk"; exit 2; }
  REMAIN=$(( END - NOW ))
  [ "$REMAIN" -lt "$INTERVAL" ] && sleep "$REMAIN" || sleep "$INTERVAL"
done
