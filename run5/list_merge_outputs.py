#!/usr/bin/env python3
"""List ts1-run5-merge kernel session outputs + fetch the kernel log via the
official Kaggle API client (same API the CLI uses). No file downloads."""
import json
import os
from collections import Counter

from kaggle.api.kaggle_api_extended import (
    ApiListKernelSessionOutputRequest,
    KaggleApi,
)

KERNEL = "zainislamicstudio/ts1-run5-merge"
OUTDIR = os.path.expanduser("~/workspace/restaurant-ai/run5/merge")

api = KaggleApi()
api.authenticate()
owner, slug = KERNEL.split("/")

page_tok = None
all_files = []
log_text = None
pages = 0
while True:
    with api.build_kaggle_client() as kaggle:
        req = ApiListKernelSessionOutputRequest()
        req.user_name = owner
        req.kernel_slug = slug
        api._set_paging(req, 100, page_tok)
        resp = kaggle.kernels.kernels_api_client.list_kernel_session_output(req)
    pages += 1
    if pages == 1:
        print("response attrs:", [a for a in dir(resp)
                                  if not a.startswith("_")][:30])
        if resp.files:
            f0 = resp.files[0]
            print("file item attrs:", [a for a in dir(f0)
                                       if not a.startswith("_")][:30])
    for f in resp.files or []:
        all_files.append({
            "file_name": getattr(f, "file_name", None),
            "size": getattr(f, "size", None),
            "url": bool(getattr(f, "url", None)),
        })
    if getattr(resp, "log", None) and log_text is None:
        log_text = resp.log
    page_tok = getattr(resp, "next_page_token", None)
    print(f"page {pages}: {len(resp.files or [])} files, "
          f"more={'yes' if page_tok else 'no'}")
    if not page_tok:
        break

print(f"TOTAL: {len(all_files)} output files across {pages} pages")
top = Counter(f["file_name"].split("/")[0] for f in all_files)
print("by top dir:", dict(top))
tot_size = sum(f["size"] or 0 for f in all_files)
print("total size bytes:", tot_size)

# key files: merged annotations / manifest / out tree
key = [f["file_name"] for f in all_files
       if f["file_name"].startswith("out/")
       or f["file_name"].endswith((".json", ".log", ".py", ".txt"))]
print("key files:")
for k in sorted(key):
    print("  ", k)

with open(os.path.join(OUTDIR, "kernel_output_listing.json"), "w") as fh:
    json.dump({"total_files": len(all_files), "total_size": tot_size,
               "files": all_files}, fh, indent=1)

if log_text:
    lp = os.path.join(OUTDIR, "ts1-run5-merge.log")
    with open(lp, "w", encoding="utf-8") as fh:
        fh.write(log_text)
    print(f"kernel log saved: {lp} ({len(log_text)} chars)")
else:
    print("NO kernel log in API response")
