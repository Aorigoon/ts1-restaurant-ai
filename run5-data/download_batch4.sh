#!/bin/bash
# Batch 4 downloads — COCO format. Lives in workspace (survives restarts).
# Log: ~/workspace/restaurant-ai/run5-data/download_batch4.log
# Same resume-safe staging logic as batch 2/3.
D=~/workspace/restaurant-ai/run5-data/datasets
LOG=~/workspace/restaurant-ai/run5-data/download_batch4.log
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
dl pranav-tables pranav-k-uufms my-first-project-gcouo 3
dl xthza-restaurant-model restaurant-xthza restaurant-model 1
dl studies-clean-messy-table studies-zoot6 yolo-3pqrf 2
log "ALL BATCH 4 DONE"
