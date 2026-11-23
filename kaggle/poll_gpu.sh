#!/bin/bash
# Poll the GPU run-3 kernel: status every 5 min; on COMPLETE download
# outputs and print history + epoch lines.
# NOTE (12:13 PKT 17 Nov): mid-run progress is NOT available via CLI —
# `kaggle kernels pull` on a RUNNING kernel returns the source-only
# notebook (0 outputs), and `kaggle kernels output` returns nothing
# until the run completes. Loss/mAP come at completion via
# history.json + run.log. (The live log IS visible on the kernel page
# in a browser.)
K=~/workspace/stt-project/.venv/bin/kaggle
ID=zainislamicstudio/ts1-run3-gpu-run-14-epochs
OUT=~/workspace/restaurant-ai/kaggle/gpu/output
for i in $(seq 1 25); do
  S=$($K kernels status "$ID" 2>&1 | tail -1)
  echo "$(TZ=Asia/Karachi date '+%H:%M PKT') $S"
  case "$S" in
    *COMPLETE*)
      echo "TERMINAL: COMPLETE"
      $K kernels output "$ID" -p "$OUT" 2>&1 | tail -3
      echo "--- history.json ---"
      cat "$OUT/checkpoints-gpu/history.json" 2>/dev/null \
        || echo "(history not in output)"
      echo "--- epoch lines from run.log ---"
      grep -E "\[train\] epoch [0-9]+ done|\[eval\] mAP|\[train\] DONE" \
        "$OUT/run.log" 2>/dev/null || echo "(no run.log in output)"
      break;;
    *FAILED*|*ERROR*|*CANCELLED*)
      echo "TERMINAL: $S"
      break;;
  esac
  sleep 300
done
echo "gpu poll loop ended after $i checks"
