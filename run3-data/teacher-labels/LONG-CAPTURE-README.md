# TS1 long-clip capture pipeline (base store: Supladoz)

Zain changed the plan on 16 Nov 22:21 PKT: the 2-minute clips are CANCELLED.
We now capture LONG clips (40 min–2 h) from the Supladoz live stream so the
data pool is big BEFORE cleaning shrinks it. Big pool first, junk out later.

## Scripts

- `capture_long.sh <youtube_url> <out_prefix> <total_minutes> <segment_minutes>`
  Checks the stream is live (yt-dlp, exits 1 if not), then captures with
  ffmpeg into TS segments `<out_prefix>_seg%03d.ts` (segment muxer,
  `-reset_timestamps 1`, stream copy, no audio). TS is REQUIRED: a killed
  ffmpeg leaves playable segments; mp4 would lose everything. Writes
  `<out_prefix>.manifest.json` (segments + ffprobe durations + totals) and
  prints a summary. Fractional minutes are accepted (0.5 = 30 s). If ffmpeg
  dies mid-capture, the manifest is still written for whatever was captured.
  Example:
  `./capture_long.sh "https://www.youtube.com/watch?v=9oo2RUH7nE4" clips/supladoz_20261117_1700pht_long 120 10`
- `extract_base_frames.py <clip_prefix> <fps>`
  Finds all `<clip_prefix>_seg*.ts`, samples frames at the given fps across
  the WHOLE clip in one ffmpeg run over the concat demuxer (continuous time,
  no per-segment restart), writes `frames-base/<basename>_f%03d.jpg` (q:v 3),
  and appends to `base_frames_manifest.json`
  (`{frame: {stream: "supladoz", clip: <prefix>, t: seconds}}`,
  t = (frame_index-1) * (1/fps)). Skips extraction if frames for the prefix
  already exist.
  Example: `python3 extract_base_frames.py clips/supladoz_20261117_1700pht_long 1/30`

## The 5 rounds (17 Nov, Supladoz Restobar Davao, video 9oo2RUH7nE4)

| Round | Cron (PKT) | Venue time (PHT) | Length | Frames @1/30 |
|-------|------------|------------------|--------|--------------|
| R1 | 04:07 | 07:00 subah | 40 min | 80 |
| R2 | 09:07 | 12:00 dopahar | 60 min | 120 |
| R3 | 14:07 | 17:00 shaam | 120 min | 240 |
| R4 | 19:07 | 22:00 raat | 120 min | 240 |
| R5 | 22:07 | 01:30 aadhi raat (18 Nov) | 40 min | 80 |
| **Total** | | | **380 min** | **760** |

Recommended segment size: 10 min (12 segments per 2 h round).
Disk: measured ~6 MB/min steady-state → ~2–4 GB total. 83 GB free.

## Where things live

- Segments + per-clip manifest: `clips/<prefix>_seg%03d.ts`, `clips/<prefix>.manifest.json`
- Frames: `frames-base/<basename>_f%03d.jpg`
- Frame manifest: `base_frames_manifest.json`
- These are SEPARATE from the dinner-rush set (`frames/`, `frames_manifest.json`,
  `labels.json`) — do not mix them.

## Live test (16 Nov ~22:26 PKT, real Supladoz stream)

- `./capture_long.sh ... clips/test_long 2 0.5` → 4 segments × 30.0 s,
  total 120.0 s of requested 120 s, ffmpeg exit 0, manifest correct
  (verified independently with ffprobe). TLS/IO errors appeared in stderr
  at stream end but did not affect the capture.
- `python3 extract_base_frames.py clips/test_long 1/30` → 4 frames
  (t = 0, 30, 60, 90 s), manifest entries correct.
- Re-run correctly skipped ("already extracted (4 frames), skip").
- Test clip/frames/manifest cleaned up afterwards.

## NOT in this task

Labeling of the new base frames (teacher labels) happens LATER, after all
rounds complete — not in the capture crons. No Kaggle, no GPU, no training
here. Only the intentionally-public Supladoz stream; frames stay local,
never published.
