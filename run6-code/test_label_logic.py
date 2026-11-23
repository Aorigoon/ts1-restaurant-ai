#!/usr/bin/env python3
"""Logic test for label_frames_run6.py — runs the full main loop on CPU
with a STUBBED teacher (no model download), on 3 local frames.

Validates: tile mapping back to full-frame coords, dedupe across
full-frame + tiles, the tile-only metric, per-class/per-stream stats,
checkpoint + output JSON, --slice-classes filtering, --limit-frames.
Run:  ~/workspace/restaurant-ai/.venv/bin/python test_label_logic.py
"""
import importlib.util
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TMP = "/tmp/lf6-test"

spec = importlib.util.spec_from_file_location(
    "lf6", os.path.join(HERE, "label_frames_run6.py"))
lf6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lf6)

CALLS = {"full": 0, "tile": 0}


class StubTeacher:
    """Returns deterministic boxes. Full frames (1280x720): one box per
    class. Tiles: one NEW box per tile (tile-local [10,10,50,50] maps to
    a distinct full-frame spot per tile origin) + for the table prompt
    on 60% tiles, a box duplicating the full-frame table box (tests
    cross-pass dedupe)."""
    def __init__(self, device, use_xla=False):
        self.device = device

    def detect(self, image_pil, prompt):
        w, h = image_pil.size
        if (w, h) == (1280, 720):
            CALLS["full"] += 1
            if "table" in prompt:
                return [([100.0, 100.0, 300.0, 200.0], 0.9)]
            if "chair" in prompt:
                return [([400.0, 400.0, 450.0, 450.0], 0.8)]
            return [([600.0, 100.0, 650.0, 300.0], 0.85)]
        CALLS["tile"] += 1
        boxes = [([10.0, 10.0, 50.0, 50.0], 0.7)]
        if "table" in prompt and (w, h) == (768, 432):
            boxes.append(([100.0, 100.0, 300.0, 200.0], 0.5))
        return boxes


def run_case(name, extra_args, n_frames):
    out = os.path.join(TMP, f"{name}.json")
    stats = os.path.join(TMP, f"{name}_stats.json")
    argv = ["label_frames_run6.py",
            "--frames-dir", os.path.join(TMP, "frames"),
            "--manifest", os.path.join(TMP, "manifest.json"),
            "--out", out, "--stats-out", stats,
            "--device", "cpu"] + extra_args
    CALLS["full"] = CALLS["tile"] = 0
    old_argv = sys.argv
    sys.argv = argv
    try:
        lf6.main()
    finally:
        sys.argv = old_argv
    coco = json.load(open(out))
    st = json.load(open(stats))
    return coco, st


def main():
    # Use the stub teacher (no model download, no real inference).
    lf6.Teacher = StubTeacher
    # Setup: 3 local supladoz frames + manifest.
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(os.path.join(TMP, "frames"))
    src_dir = os.path.join(ROOT, "run5-data", "frames-base-supladoz")
    srcs = sorted(f for f in os.listdir(src_dir) if f.endswith(".jpg"))[:3]
    assert len(srcs) == 3, f"need 3 local frames, found {len(srcs)}"
    manifest = {}
    for f in srcs:
        shutil.copy(os.path.join(src_dir, f), os.path.join(TMP, "frames", f))
        manifest[f] = {"stream": "supladoz"}
    json.dump(manifest, open(os.path.join(TMP, "manifest.json"), "w"))

    # Case 1: default (all classes sliced, table 3x3@50%, others 2x2@60%).
    coco, st = run_case("all", [], 3)
    assert st["frames"] == 3, st["frames"]
    assert st["sliced_frames"] == 3, st["sliced_frames"]
    # Calls: 3 frames x 3 full passes = 9; tiles: table 9 + chair 4 +
    # person 4 = 17/frame -> 51.
    assert CALLS == {"full": 9, "tile": 51}, CALLS
    # Tile-only: every tile contributes a NEW box per class; table tiles
    # also carry a duplicate (deduped). Per frame: table 9, chair 4,
    # person 4 tile-only.
    assert st["tile_only"] == {"table": 27, "chair": 12, "person": 12}, \
        st["tile_only"]
    # Annotations per frame: 3 full + 17 tile-only = 20 -> 60 total.
    assert st["total_boxes"] == 60, st["total_boxes"]
    assert len(coco["annotations"]) == 60
    assert st["per_class"] == {"67": 30, "62": 15, "1": 15}, st["per_class"]
    assert st["per_stream"]["supladoz"] == {"frames": 3, "boxes": 60}
    # All boxes inside 1280x720.
    for a in coco["annotations"]:
        x, y, bw, bh = a["bbox"]
        assert 0 <= x and 0 <= y and x + bw <= 1280 and y + bh <= 720, a
    # The duplicated table box must NOT appear twice: only one box at
    # [100,100,300,200] per image.
    for im in coco["images"]:
        dups = [a for a in coco["annotations"]
                if a["image_id"] == im["id"] and a["category_id"] == 67
                and a["bbox"][:2] == [100.0, 100.0]]
        assert len(dups) == 1, (im["file_name"], dups)
    print("case all: OK (tile_only", st["tile_only"],
          "| total", st["total_boxes"], "| calls", CALLS, ")")

    # Case 2: slice tables only.
    coco2, st2 = run_case("table-only",
                          ["--slice-classes", "table"], 3)
    assert st2["tile_only"] == {"table": 27, "chair": 0, "person": 0} or \
        st2["tile_only"] == {"table": 27}, st2["tile_only"]
    assert st2["total_boxes"] == 3 * (3 + 9), st2["total_boxes"]
    assert CALLS == {"full": 9, "tile": 27}, CALLS
    print("case table-only: OK (tile_only", st2["tile_only"],
          "| total", st2["total_boxes"], ")")

    # Case 3: --limit-frames 2.
    _, st3 = run_case("limit2", ["--limit-frames", "2"], 2)
    assert st3["frames"] == 2 and st3["total_boxes"] == 40, st3
    print("case limit2: OK")

    # Case 4: run-5 geometry for tables (2x2@60%) — the stub ALSO emits a
    # box duplicating the full-frame table box on every 60% tile. The
    # (0,0) tile's copy is an exact duplicate (must dedupe to one box);
    # the other 3 tiles' copies map to NEW spots (tile-only).
    # Per frame: table 1 full + 4 new + 3 remapped = 8; chair/person 5.
    coco4, st4 = run_case("run5geom",
                          ["--table-grid", "2", "--table-frac", "0.6"], 3)
    assert st4["tile_only"] == {"table": 21, "chair": 12, "person": 12}, \
        st4["tile_only"]
    assert st4["total_boxes"] == 54, st4["total_boxes"]
    assert CALLS == {"full": 9, "tile": 36}, CALLS
    for im in coco4["images"]:
        dups = [a for a in coco4["annotations"]
                if a["image_id"] == im["id"] and a["category_id"] == 67
                and a["bbox"][:2] == [100.0, 100.0]]
        assert len(dups) == 1, (im["file_name"], dups)
    print("case run5geom: OK (tile_only", st4["tile_only"],
          "| total", st4["total_boxes"], "| dedupe verified)")

    print("ALL LABEL-LOGIC TESTS PASSED")


if __name__ == "__main__":
    main()
