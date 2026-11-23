#!/usr/bin/env python3
"""TS1 run-3 retest — run the SAME test sets as run 2 with
checkpoints-gpu/best.pt, changing ONLY the checkpoint path.

Reuses footage_test.py + live_restaurant_test.py code verbatim via
monkeypatching (CKPT, ANNOT_DIR, SCORE_THRESH). Run-2 result files are
never touched: all outputs go under this dir (run3-retest/).

(a) live-restaurant 180 frames (3 streams) — thresholds 0.3 + 0.2
(b) close-up clips 197 frames — threshold 0.2 (same as run 2's retest)

Usage: ../../.venv/bin/python run3_retest.py
Outputs: closeup_results.json, live_results.json,
         annotated-closeup/*.jpg, annotated-live/*.jpg
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FT = os.path.dirname(HERE)
ROOT = os.path.dirname(FT)
LIVE_DIR = os.path.join(FT, "live-restaurant")
sys.path.insert(0, FT)
sys.path.insert(0, LIVE_DIR)
sys.path.insert(0, ROOT)

import footage_test  # noqa: E402
import live_restaurant_test as live_test  # noqa: E402

RUN3_CKPT = os.path.join(ROOT, "kaggle-run3-gpu/checkpoints-gpu/best.pt")


def main():
    closeup_annot = os.path.join(HERE, "annotated-closeup")
    live_annot = os.path.join(HERE, "annotated-live")
    os.makedirs(closeup_annot, exist_ok=True)
    os.makedirs(live_annot, exist_ok=True)

    # ONLY the checkpoint path changes (plus output dirs + the 0.2
    # threshold for the close-up retest, matching run 2's retest).
    footage_test.CKPT = RUN3_CKPT
    footage_test.ANNOT_DIR = closeup_annot
    footage_test.SCORE_THRESH = 0.2
    live_test.ANNOT_DIR = live_annot

    cfg = dict(footage_test.CFG)
    cfg["score_thresh"] = 0.05  # decode low; filter per threshold
    model = footage_test.load_model()
    assert footage_test.CKPT == RUN3_CKPT

    print("=== (b) close-up clips @0.2 ===", flush=True)
    closeup = {"checkpoint": RUN3_CKPT, "score_thresh": 0.2,
               "table_margin": footage_test.TABLE_MARGIN, "clips": []}
    for clip in footage_test.CLIPS:
        closeup["clips"].append(footage_test.run_clip(model, cfg, clip))
    with open(os.path.join(HERE, "closeup_results.json"), "w") as f:
        json.dump(closeup, f, indent=2)

    print("=== (a) live-restaurant streams @0.3 + @0.2 ===", flush=True)
    live = {"checkpoint": RUN3_CKPT,
            "thresholds": list(live_test.THRESHOLDS),
            "table_margin": 0.25,
            "rule": ("table OCCUPIED if any person box touches the table "
                     "box expanded 25% each side; else EMPTY"),
            "clips": []}
    for clip in live_test.CLIPS:
        path = os.path.join(live_test.CLIPS_DIR, clip)
        if not os.path.exists(path):
            print(f"[skip] missing {path}")
            continue
        live["clips"].append(live_test.run_clip(model, cfg, path, clip))
    with open(os.path.join(HERE, "live_results.json"), "w") as f:
        json.dump(live, f, indent=2)

    print("[done] closeup_results.json + live_results.json + "
          "annotated frames written", flush=True)


if __name__ == "__main__":
    main()
