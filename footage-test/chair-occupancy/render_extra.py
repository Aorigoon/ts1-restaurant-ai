#!/usr/bin/env python3
"""Render extra annotated frames from saved results.json (no model run).

Used to eyeball frames the auto-picker missed: LA t=20 (2 chairs
detected, no table) and street_1 t=47 (3 chairs, one with sit
overlap 1.0) — to judge whether detected chairs are real.
"""
import json
import os
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from chair_occupancy import ANNOT_DIR, FOOTAGE, annotate  # noqa: E402

WANT = {("la_empty_patio_tables.mp4", 20.0),
        ("nyc_outdoor_dining_street_1.mp4", 47.0)}


def main():
    with open(os.path.join(HERE, "results.json")) as f:
        results = json.load(f)
    for clip in results["clips"]:
        for fr in clip["frames"]:
            if (clip["clip"], fr["t"]) not in WANT:
                continue
            cap = cv2.VideoCapture(os.path.join(FOOTAGE, clip["clip"]))
            cap.set(cv2.CAP_PROP_POS_FRAMES,
                    int(fr["t"] * cap.get(cv2.CAP_PROP_FPS)))
            ok, frame = cap.read()
            cap.release()
            if not ok:
                print(f"[skip] could not read {clip['clip']} t={fr['t']}")
                continue
            persons = [(p["box"], p["score"]) for p in fr["persons"]]
            tables = [{
                "box": t["box"], "score": t["score"],
                "chairs": [{"box": c["box"], "score": c["score"],
                            "occupied": c["occupied"],
                            "sit_overlap": c["sit_overlap"]}
                           for c in t["chairs"]]}
                for t in fr["tables"]]
            unlinked = [{"box": c["box"], "score": c["score"],
                         "occupied": c["occupied"],
                         "sit_overlap": c["sit_overlap"]}
                        for c in fr["unlinked"]]
            out = os.path.join(
                ANNOT_DIR,
                f"extra_{clip['clip'][:-4]}_t{int(fr['t']):03d}s.jpg")
            cv2.imwrite(out, cv2.cvtColor(
                annotate(frame, persons, tables, unlinked),
                cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
            print(f"[wrote] {out}")


if __name__ == "__main__":
    main()
