#!/usr/bin/env python3
"""Cross-dataset duplicate check for run-5 public datasets.

Computes a 64-bit dhash for every image in datasets/*/ and finds pairs from
DIFFERENT datasets with Hamming distance <= 2 (same threshold as
clean_dataset.py). Such pairs would double-count in training if the merge
concatenates datasets naively.

Method: bucket hashes by four 16-bit blocks; two hashes with Hamming <= 2
share at least two identical blocks, so candidate pairs come from buckets.
Also reports byte-identical files (sha256).

Output: cross-dataset-dups.json next to this script:
  {exact: [[dsA, fileA, dsB, fileB], ...],
   near:  [[dsA, fileA, dsB, fileB, hamming], ...],
   summary: {...}}
This script only REPORTS — it does not delete anything.
"""
import glob
import hashlib
import json
import os
from collections import defaultdict

from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
DS = os.path.join(BASE, "datasets")


def dhash(path):
    try:
        im = Image.open(path).convert("L").resize((9, 8))
    except Exception:
        return None
    px = list(im.getdata())
    h = 0
    for r in range(8):
        for c in range(8):
            h = (h << 1) | (1 if px[r * 9 + c] > px[r * 9 + c + 1] else 0)
    return h


def ham(a, b):
    return bin(a ^ b).count("1")


def main():
    files = []
    for p in sorted(glob.glob(os.path.join(DS, "*", "*", "*.jpg")) +
                    glob.glob(os.path.join(DS, "*", "*", "*.jpeg")) +
                    glob.glob(os.path.join(DS, "*", "*", "*.png"))):
        ds = p.split(os.path.sep)[-3]
        files.append((ds, p))
    print(f"images: {len(files)}")

    hashes = {}
    by_sha = defaultdict(list)
    for ds, p in files:
        h = dhash(p)
        if h is not None:
            hashes[(ds, p)] = h
        try:
            with open(p, "rb") as f:
                by_sha[hashlib.sha256(f.read()).hexdigest()].append((ds, p))
        except Exception:
            pass

    exact = []
    for sha, group in by_sha.items():
        dss = {ds for ds, _ in group}
        if len(dss) > 1:
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    if group[i][0] != group[j][0]:
                        exact.append([group[i][0], os.path.relpath(group[i][1], DS),
                                      group[j][0], os.path.relpath(group[j][1], DS)])

    # bucket by 16-bit blocks
    buckets = defaultdict(list)
    for key, h in hashes.items():
        for b in range(4):
            buckets[(b, (h >> (16 * b)) & 0xFFFF)].append(key)

    seen = set()
    near = []
    for bucket in buckets.values():
        if len(bucket) < 2:
            continue
        for i in range(len(bucket)):
            for j in range(i + 1, len(bucket)):
                a, b = bucket[i], bucket[j]
                if a[0] == b[0]:
                    continue
                pair = (a, b) if a < b else (b, a)
                if pair in seen:
                    continue
                seen.add(pair)
                d = ham(hashes[a], hashes[b])
                if d <= 2:
                    near.append([a[0], os.path.relpath(a[1], DS),
                                 b[0], os.path.relpath(b[1], DS), d])

    # dedup near pairs that are also exact (keep them in exact only)
    exact_set = {(e[0], e[1], e[2], e[3]) for e in exact} | \
                {(e[2], e[3], e[0], e[1]) for e in exact}
    near = [n for n in near if (n[0], n[1], n[2], n[3]) not in exact_set]

    out = {
        "images_checked": len(files),
        "exact_cross_dataset_pairs": exact,
        "near_cross_dataset_pairs_hamming_le2": near,
        "summary": {
            "exact_pairs": len(exact),
            "near_pairs": len(near),
            "datasets_with_exact_overlap": sorted({e[0] for e in exact} | {e[2] for e in exact}),
            "datasets_with_near_overlap": sorted({n[0] for n in near} | {n[2] for n in near}),
        },
    }
    with open(os.path.join(BASE, "cross-dataset-dups.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
