#!/bin/bash
# TS1 RUN 5 merge kernel monitor — polls status, downloads outputs on COMPLETE.
# Log: ~/workspace/restaurant-ai/run5/monitor_merge_run5.log
KAGGLE="$HOME/workspace/stt-project/.venv/bin/kaggle"
KERNEL="zainislamicstudio/ts1-run5-merge"
LOG="$HOME/workspace/restaurant-ai/run5/monitor_merge_run5.log"
OUTDIR="$HOME/workspace/restaurant-ai/run5/merge"
START_EPOCH=$(date +%s)

log() { echo "[$(TZ=Asia/Karachi date '+%Y-%m-%d %H:%M:%S PKT')] $*" | tee -a "$LOG"; }

log "MONITOR START (pid $$) kernel=$KERNEL max 3h, poll every 12 min"

for i in $(seq 1 15); do
  ELAPSED_MIN=$(( ($(date +%s) - START_EPOCH) / 60 ))
  STATUS_OUT=$("$KAGGLE" kernels status "$KERNEL" 2>&1)
  RC=$?
  log "poll #$i elapsed=${ELAPSED_MIN}m rc=$RC :: $STATUS_OUT"
  case "$STATUS_OUT" in
    *COMPLETE*)
      log "STATUS=COMPLETE — downloading outputs to $OUTDIR"
      mkdir -p "$OUTDIR"
      "$KAGGLE" kernels output "$KERNEL" -p "$OUTDIR" >> "$LOG" 2>&1
      DL_RC=$?
      log "download rc=$DL_RC"
      log "--- output tree (top 2 levels) ---"
      find "$OUTDIR" -maxdepth 2 | head -50 >> "$LOG" 2>&1
      log "--- total size ---"
      du -sh "$OUTDIR" >> "$LOG" 2>&1
      log "--- file counts ---"
      find "$OUTDIR" -type f | wc -l >> "$LOG" 2>&1
      for f in "$OUTDIR/manifest.json" "$OUTDIR/expected.json" "$OUTDIR/out/manifest.json" "$OUTDIR/out/expected.json"; do
        if [ -f "$f" ]; then log "--- $f ---"; cat "$f" >> "$LOG" 2>&1; fi
      done
      # merged annotation counts if present
      for jf in "$OUTDIR/merged_annotations/instances_train2017.json" "$OUTDIR/merged_annotations/instances_val2017.json" "$OUTDIR/out/merged_annotations/instances_train2017.json" "$OUTDIR/out/merged_annotations/instances_val2017.json"; do
        if [ -f "$jf" ]; then log "--- counts $jf ---"; python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print('images:',len(d.get('images',[])),'annotations:',len(d.get('annotations',[])))" "$jf" >> "$LOG" 2>&1; fi
      done
      log "MONITOR DONE: COMPLETE, outputs downloaded"
      exit 0
      ;;
    *FAILED*|*ERROR*|*CANCELLED*)
      log "STATUS=FAILED/ERROR/CANCELLED — fetching partial outputs/log"
      mkdir -p "$OUTDIR"
      "$KAGGLE" kernels output "$KERNEL" -p "$OUTDIR" >> "$LOG" 2>&1
      log "--- partial output tree ---"
      find "$OUTDIR" -maxdepth 3 | head -80 >> "$LOG" 2>&1
      log "MONITOR DONE: kernel failed — see log above"
      exit 1
      ;;
  esac
  if [ "$i" -lt 15 ]; then
    sleep 720
  fi
done

log "MONITOR TIMEOUT: still RUNNING after ~3h (15 polls)"
exit 2
