#!/usr/bin/env python3
"""Fetch Roboflow Universe thumbnail URLs for given project slugs.
Usage: rf_thumb.py "ws/project" ["ws/project" ...]
Prints: Name | ws | thumb=<url> | ann=<url or None>
The thumbnail is fetched from the Universe search API by querying the
project name; results are matched on workspace slug.
"""
import sys
import urllib.parse
import urllib.request

sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
sys.path.insert(0, "/home/hatch/workspace/restaurant-ai/run5-data")
from rf_search import search


def main():
    for spec in sys.argv[1:]:
        ws, proj = spec.split("/", 1)
        # query by project slug (dash/underscore-insensitive search)
        q = proj.replace("-", " ").replace("_", " ")
        found = False
        for page in (1, 2):
            d = search(q, page)
            for r in d.get("results", []):
                rws = r.get("workspace")
                if isinstance(rws, dict):
                    rws = rws.get("url")
                if rws == ws and r.get("url", "").endswith("/" + proj):
                    thumb = r.get("thumbnail") or ""
                    ann = r.get("annotationThumbnail") or ""
                    print(f"{r.get('name')} | {ws} | thumb={thumb} | ann={ann or None}")
                    found = True
                    break
            if found:
                break
        if not found:
            print(f"{spec} | NOT FOUND in search")


if __name__ == "__main__":
    main()
