#!/usr/bin/env python3
"""TS1 run 5 — targeted download of ONLY the checkpoint files from the
COMPLETE train kernel, without the 10.5 GB full-output zip.

Why: the monitor's full-zip download restarted from 0 after a VM reboot
truncated the 9.3 GB partial file, and reboots keep happening (~2 in 3h).
This script pages the kernel-output listing SLOWLY (1 call / 2s = 30/min,
far below the burst rate that 429'd before) and stops as soon as best.pt
+ history.json are found. It downloads only files under checkpoints-run5/.

On HTTP 429 it stops immediately (exit 3) — the monitor's zip download
continues independently as fallback.

Usage: ~/workspace/stt-project/.venv/bin/python download_checkpoints.py
Output: run5/train-output/checkpoints-run5/{best.pt, history.json,
        checkpoint_ep*.pt} + ts1-run5-gpu-14-epochs.log
"""
import os
import re
import sys
import time

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTDIR = os.path.join(ROOT, "run5", "train-output")
KERNEL = "zainislamicstudio/ts1-run5-gpu-14-epochs"
WANT = re.compile(r"^checkpoints-run5/(best\.pt|history\.json|checkpoint_ep\d+\.pt)$")
PAGE_SIZE = 200
SLEEP_BETWEEN_PAGES = 2.0
MAX_PAGES = 400


def main():
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import (
        ApiListKernelSessionOutputRequest,
    )

    api = KaggleApi()
    api.authenticate()
    os.makedirs(os.path.join(OUTDIR, "checkpoints-run5"), exist_ok=True)

    found = {}
    token = None
    page = 0
    log_saved = False
    while page < MAX_PAGES:
        page += 1
        with api.build_kaggle_client() as kaggle:
            req = ApiListKernelSessionOutputRequest()
            req.user_name = "zainislamicstudio"
            req.kernel_slug = "ts1-run5-gpu-14-epochs"
            req.page_size = PAGE_SIZE
            if token:
                req.page_token = token
            try:
                resp = kaggle.kernels.kernels_api_client.list_kernel_session_output(req)
            except Exception as e:
                msg = str(e)
                if "429" in msg or "rate" in msg.lower():
                    print(f"[429] rate limited on page {page} — STOPPING",
                          flush=True)
                    return 3
                raise
        files = resp.files or []
        print(f"[page {page}] {len(files)} files, "
              f"first={files[0].file_name if files else '-'}", flush=True)
        if not log_saved and getattr(resp, "log", None):
            with open(os.path.join(OUTDIR, "ts1-run5-gpu-14-epochs.log"),
                      "w", encoding="utf-8") as f:
                f.write(resp.log)
            print("[log] kernel log saved", flush=True)
            log_saved = True
        for item in files:
            if WANT.match(item.file_name):
                found[item.file_name] = item.url
                print(f"[match] {item.file_name}", flush=True)
        have_best = "checkpoints-run5/best.pt" in found
        have_hist = "checkpoints-run5/history.json" in found
        token = getattr(resp, "next_page_token", None)
        if have_best and have_hist:
            print("[done] best.pt + history.json located — "
                  "stopping paging", flush=True)
            break
        if not token:
            print("[done] no more pages", flush=True)
            break
        time.sleep(SLEEP_BETWEEN_PAGES)

    if "checkpoints-run5/best.pt" not in found:
        print("[FAIL] best.pt not found in listing", flush=True)
        return 1
    if "checkpoints-run5/history.json" not in found:
        print("[WARN] history.json not found — continuing with best.pt",
              flush=True)

    for name, url in sorted(found.items()):
        dest = os.path.join(OUTDIR, name)
        print(f"[dl] {name} ...", flush=True)
        r = requests.get(url, stream=True, timeout=300)
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        got = 0
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
                    got += len(chunk)
        print(f"[dl] {name}: {got} bytes"
              f"{' OK' if total == 0 or got == total else ' SIZE MISMATCH!'}",
              flush=True)
        if total and got != total:
            return 2
    print("[ALL DONE]", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
