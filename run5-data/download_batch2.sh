#!/bin/bash
# Batch 2 downloads — COCO format. Lives in workspace (survives restarts).
# Log: ~/workspace/restaurant-ai/run5-data/download_batch2.log
# Resume-safe: downloads go to a staging dir first; the zip is moved into the
# dataset dir only on success, so a partial zip never looks complete.
# Skips a dataset if its dir already contains extracted images.
D=~/workspace/restaurant-ai/run5-data/datasets
LOG=~/workspace/restaurant-ai/run5-data/download_batch2.log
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
dl busy-empty-seats testdataset-zmsiq dataset_busy_empty 8
dl irish-restaurant 2024-2ndsem-irish-leann-mediamar-3a restaurant-djom9 1
dl zd5q8-restaurant restaurant-zd5q8 restaurant-hluy9 14
dl testmlher-restaurant test-mlher restaurant-xdxm2 3
dl riricva-canteen riricva canteen-9xwww 1
dl jade-dining-tables jade-arwen dining-tables 2
dl cctv-coffee-shop cctv-jv9xz coffee-shop-location-decision-e32i0 5
dl hawker-standing hawker hawker-etfy5 3
dl aaa-chair-person aaa-wst3z chair-person-b2kg8 2
dl teste-person-chair teste-gxtgx person-chair 1
dl datasetvision-restaurant datasetvision restaurant-inference 1
dl vic-9classes vic-bukru yolov8_9classes 19
dl furniture-rooms new-workspace-8gocr furniture-wldhk 1
dl mbstakehome-chair-occupancy mbstakehome chair-occupancy 2
dl restarant-restaurant restarant restaurant-smlmu 2
log "ALL BATCH 2 DONE"
