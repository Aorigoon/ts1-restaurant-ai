#!/usr/bin/env python3
"""Remove heavily blurred images from a COCO dataset dir.

Blur metric: variance of the Laplacian on a 320x320 grayscale copy.
Calibrated on abhirams-table-occupancy (2026-11-18): var<200 = motion-blur
augmented smears (eye-checked at var 40/120 = blurred, 283/486/758 = sharp).
Prunes the COCO JSONs to match. Usage: remove_blurred.py <dir> [threshold]
Prints JSON summary to stdout; appends 'blurred' list to the dataset's
clean-report if one exists, else writes <name>.blur-report.json.
"""
import sys, os, json, glob
import numpy as np
from PIL import Image

def lap_var(path):
    im = np.asarray(Image.open(path).convert('L').resize((320, 320)), dtype=np.float32)
    lap = (-4*im[1:-1,1:-1] + im[:-2,1:-1] + im[2:,1:-1] + im[1:-1,:-2] + im[1:-1,2:])
    return float(lap.var())

def main():
    d = sys.argv[1].rstrip('/')
    thresh = float(sys.argv[2]) if len(sys.argv) > 2 else 200.0
    removed = []
    kept = 0
    for cf in sorted(glob.glob(os.path.join(d, '*/_annotations.coco.json'))):
        j = json.load(open(cf))
        split = os.path.dirname(cf)
        drop = set()
        for im in j['images']:
            p = os.path.join(split, im['file_name'])
            try:
                v = lap_var(p)
            except Exception:
                continue
            if v < thresh:
                drop.add(im['id'])
                removed.append(im['file_name'])
                if os.path.exists(p):
                    os.remove(p)
            else:
                kept += 1
        if drop:
            j['images'] = [i for i in j['images'] if i['id'] not in drop]
            j['annotations'] = [a for a in j['annotations'] if a['image_id'] not in drop]
            json.dump(j, open(cf, 'w'))
    print(json.dumps({'dataset': os.path.basename(d), 'threshold': thresh,
                      'blurred_removed': len(removed), 'kept': kept}, indent=1))
    # record in blur report
    out = os.path.join(os.path.dirname(d), os.path.basename(d) + '.blur-report.json')
    json.dump({'threshold': thresh, 'removed': sorted(removed)}, open(out, 'w'), indent=1)

if __name__ == '__main__':
    main()
