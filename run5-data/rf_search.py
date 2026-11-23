#!/usr/bin/env python3
"""Roboflow Universe search via the connector's surrogate auth.
Usage: rf_search.py "<query>" [page]
Prints: count, page, then one line per result:
  - Name | ws=<workspace> | imgs=<n> | classes=[...] | type=<type> | <universe url>
"""
import json
import sys
import urllib.parse
import urllib.request

sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
from dynamic_credentials import url_with_surrogate_query_param, read_json_response

CONNECTOR = "custom.roboflow"
API = "https://api.roboflow.com"
ALLOWED = ["api.roboflow.com", "serverless.roboflow.com", "storage.googleapis.com"]


def search(query, page=1):
    q = urllib.parse.quote(query)
    url = url_with_surrogate_query_param(
        f"{API}/universe/search?q={q}&page={page}", CONNECTOR, allowed_hosts=ALLOWED
    )
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=60) as resp:
        return read_json_response(resp)


def main():
    query = sys.argv[1]
    page = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    d = search(query, page)
    results = d.get("results", [])
    print(f"count: {len(results)} page: {page}")
    for r in results:
        ws = r.get("workspace")
        if isinstance(ws, dict):
            ws = ws.get("url")
        print(
            f"- {r.get('name')} | ws={ws} | imgs={r.get('images')} "
            f"| lic={r.get('license')} | latestV={r.get('latestVersion')} "
            f"| classes={r.get('classes')} | type={r.get('type')} | {r.get('url')}"
        )


if __name__ == "__main__":
    main()
