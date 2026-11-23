#!/bin/bash
# Batch 3 downloads — COCO format. Lives in workspace (survives restarts).
# Log: ~/workspace/restaurant-ai/run5-data/download_batch3.log
# Same resume-safe staging logic as batch 2.
D=~/workspace/restaurant-ai/run5-data/datasets
LOG=~/workspace/restaurant-ai/run5-data/download_batch3.log
STAGE=~/workspace/restaurant-ai/run5-data/.download-stage
mkdir -p "$STAGE"
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
dl() { # name ws project version
  local name="$1" ws="$2" pr="$3" ver="$4"
  if find "$D/$name" -maxdepth 3 -iname '*.jpg' -print -quit 2>/dev/null | grep -q .; then
    log "SKIP $name (extracted images present)"; return
  fi
  if [ -f "$D/$name/$pr-$ver-coco.zip" ]; then log "SKIP $name (complete zip present)"; return; fi
  log "START $name ($ws/$pr v$ver)"
  mkdir -p "$D/$name"
  rm -rf "$STAGE/$name"; mkdir -p "$STAGE/$name"
  python3 ~/workspace/custom-connectors/custom.roboflow/bin/roboflow_api.py download "$ws" "$pr" "$ver" coco "$STAGE/$name" >> "$LOG" 2>&1
  rc=$?
  if [ $rc -eq 0 ] && [ -f "$STAGE/$name/$pr-$ver-coco.zip" ]; then
    mv "$STAGE/$name/$pr-$ver-coco.zip" "$D/$name/"
    log "DONE $name"
  else
    log "FAILED $name rc=$rc"
  fi
  rm -rf "$STAGE/$name"
  df -h /home/hatch | tail -1 | tee -a "$LOG"
}
dl aso-tables aso-msljs tables-svu8g 1
dl mudassir-table-detection mudassirs-workspace-kenwy restaurant-table-detection-cvbm0 2
dl vijay-seat-detection vijays-workspace-k0urs seat-detection-u8zdc 6
dl sua-seat-detection sua-pqhrg seat-detection-txp2l 1
dl dining-room-smcna object-detection-smcna dining-room-5o6ks 3
log "ALL BATCH 3 DONE"
