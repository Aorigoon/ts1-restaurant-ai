#!/usr/bin/env python3
"""Clean run-5 extracted frames (worker 3).

Moves (never deletes outright) bad frames into _removed_<reason>/ subdirs:
  - dark:    mean grayscale brightness < DARK_MAX (black/night-dead frames)
  - blur:    Laplacian variance < BLUR_MIN (severely blurred frames)
  - dupe:    near-duplicate of an earlier KEPT frame (dhash Hamming <= 2)
  - corrupt: PIL cannot load the file

Usage: python3 clean_frames.py <frames_dir> [--dry-run]
       [--dark-max 12] [--blur-min 8] [--no-dedupe]
       [--min-gap-frames K]
Writes <frames_dir>.clean-report.json with counts + moved lists.
Thresholds are conservative: when in doubt the frame is KEPT. Eye-check the
contact sheet afterwards for offline/error/ad screens (not auto-detected).
--min-gap-frames K: a near-duplicate is still KEPT if at least K frames
  (in sorted order) have passed since the last kept frame. At 1/30s
  extraction, K=2 guarantees >=1 kept frame per 60s even for a static
  scene — use for distant-table streams where empty distant tables are
  the training signal (Zain, 2026-11-18: distant-table recall is the
  top priority for run-5).
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np
from PIL import Image


def laplacian_var(gray):
    """Variance of the Laplacian (3x3 kernel) via numpy — no cv2 needed."""
    a = gray.astype(np.float32)
    lap = (-4 * a[1:-1, 1:-1] + a[:-2, 1:-1] + a[2:, 1:-1]
           + a[1:-1, :-2] + a[1:-1, 2:])
    return float(lap.var())


def dhash(gray_small):
    """64-bit difference hash from a 9x8 grayscale array."""
    diff = gray_small[:, 1:] > gray_small[:, :-1]
    h = 0
    for b in diff.flatten():
        h = (h << 1) | int(b)
    return h


def hamming(a, b):
    return bin(a ^ b).count("1")


def stats(path):
    """Return (mean_brightness, laplacian_var, dhash) or None if corrupt."""
    try:
        with Image.open(path) as im:
            im = im.convert("L")
            small = np.asarray(im.resize((9, 8), Image.BILINEAR), dtype=np.int16)
            arr = np.asarray(im.resize((320, 180), Image.BILINEAR))
    except Exception:
        return None
    return float(arr.mean()), laplacian_var(arr), dhash(small)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames_dir")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--dark-max", type=float, default=12.0)
    ap.add_argument("--blur-min", type=float, default=8.0)
    ap.add_argument("--no-dedupe", action="store_true")
    ap.add_argument("--min-gap-frames", type=int, default=0,
                    help="keep a dupe if >=K frames since last kept frame")
    args = ap.parse_args()

    fdir = args.frames_dir
    files = sorted(f for f in os.listdir(fdir) if f.lower().endswith(".jpg"))
    print(f"{fdir}: {len(files)} frames")

    removed = {"dark": [], "blur": [], "dupe": [], "corrupt": []}
    kept_hashes = []  # (hash, filename) of kept frames, for dedupe
    last_kept_pos = -10 ** 9

    for pos, fn in enumerate(files):
        p = os.path.join(fdir, fn)
        st = stats(p)
        if st is None:
            removed["corrupt"].append(fn)
            continue
        mean_b, lap_var, dh = st
        if mean_b < args.dark_max:
            removed["dark"].append(fn)
            continue
        if lap_var < args.blur_min:
            removed["blur"].append(fn)
            continue
        if not args.no_dedupe:
            if (any(hamming(dh, kh) <= 2 for kh, _ in kept_hashes)
                    and pos - last_kept_pos < args.min_gap_frames):
                removed["dupe"].append(fn)
                continue
        kept_hashes.append((dh, fn))
        last_kept_pos = pos

    total_removed = sum(len(v) for v in removed.values())
    print(f"keep: {len(files) - total_removed}  remove: {total_removed} "
          f"(dark {len(removed['dark'])}, blur {len(removed['blur'])}, "
          f"dupe {len(removed['dupe'])}, corrupt {len(removed['corrupt'])})")

    if not args.dry_run:
        for reason, fns in removed.items():
            if not fns:
                continue
            dest = os.path.join(fdir, f"_removed_{reason}")
            os.makedirs(dest, exist_ok=True)
            for fn in fns:
                shutil.move(os.path.join(fdir, fn), os.path.join(dest, fn))
        print("moved to _removed_<reason>/ subdirs (nothing deleted)")

    report = {"dir": fdir, "total": len(files),
              "kept": len(files) - total_removed, "removed": removed,
              "dark_max": args.dark_max, "blur_min": args.blur_min,
              "min_gap_frames": args.min_gap_frames,
              "dry_run": args.dry_run}
    with open(fdir.rstrip("/") + ".clean-report.json", "w") as f:
        json.dump(report, f, indent=1)
    print("report:", fdir.rstrip("/") + ".clean-report.json")


if __name__ == "__main__":
    main()
