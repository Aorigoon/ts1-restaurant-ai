#!/bin/bash
KAGGLE=~/workspace/stt-project/.venv/bin/kaggle
KERNEL=zainislamicstudio/ts1-run5-teacher-labels-grounding-dino
LOG=~/workspace/restaurant-ai/run5/monitor_run5.log
echo "Monitor (re)started $(date -u +%FT%TZ)" | tee -a "$LOG"
# Poll every 12 min, up to 14 polls (~2h48m; kernel started ~16:09 PKT, 3h deadline ~19:09 PKT)
for i in $(seq 1 14); do
  sleep 720
  OUT=$("$KAGGLE" kernels status "$KERNEL" 2>&1)
  echo "$(date -u +%FT%TZ) poll $i: $OUT" | tee -a "$LOG"
  case "$OUT" in
    *COMPLETE*) echo "RESULT:COMPLETE" | tee -a "$LOG"; exit 0;;
    *FAILED*|*ERROR*) echo "RESULT:FAILED" | tee -a "$LOG"; exit 1;;
  esac
done
echo "RESULT:STUCK_OVERDUE after 14 polls" | tee -a "$LOG"
exit 2
