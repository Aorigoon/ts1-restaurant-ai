#!/bin/bash
# extract_run5.sh <stream_dir> <prefix> <fps>
# Extracts frames from all <prefix>_seg*.ts in <stream_dir> into
# ~/workspace/restaurant-ai/run5-data/frames/<stream>/<prefix>_f%04d.jpg
# via one ffmpeg run over the concat demuxer (continuous time).
set -e
SDIR="$1"; PREFIX="$2"; FPS="${3:-1/30}"
STREAM=$(basename "$SDIR")
OUT=~/workspace/restaurant-ai/run5-data/frames/"$STREAM"
mkdir -p "$OUT"
LIST=$(mktemp)
for f in "$SDIR"/"${PREFIX}"_seg*.ts; do echo "file '$f'" >> "$LIST"; done
N=$(wc -l < "$LIST")
if [ "$N" -eq 0 ]; then echo "no segments for $PREFIX in $SDIR"; rm "$LIST"; exit 1; fi
echo "extracting $N segments ($PREFIX) at fps=$FPS -> $OUT"
ffmpeg -hide_banner -loglevel error -f concat -safe 0 -i "$LIST" -vf "fps=$FPS" -q:v 3 "$OUT/${PREFIX}_f%04d.jpg" -y
rm "$LIST"
echo "done: $(ls "$OUT"/${PREFIX}_f*.jpg | wc -l) frames"
